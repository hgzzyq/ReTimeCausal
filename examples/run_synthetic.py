"""Run a fixed demonstration, a seeded synthetic experiment or a tensor directory."""
import argparse
import hashlib
import json
import random
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import igraph as ig
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from data import generate_data, loadDataset
from retimecausal import (ReTimeCausal, calculate_f1_score_multilag,
                          count_accuracy_multilag, get_logger)
from retimecausal.pipeline import build_validation_mask


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    ig.set_random_number_generator(random)
    torch.manual_seed(seed)


def load_linear_example():
    path = ROOT / "benchmarks" / "lr20_lag1.npz"
    expected = json.loads((path.parent / "sha256.json").read_text())[path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        full, mask, graph = (torch.from_numpy(archive[key])
                             for key in ("fulldata", "mask_80", "W_lag"))
    return full.masked_fill(mask, torch.nan), mask, full, graph


def load_inputs(cfg):
    d = cfg.data
    if d.data_dir:
        def load(key):
            return torch.load(Path(d.data_dir) / f"{key}.pt",
                              map_location="cpu", weights_only=True)
        return tuple(load(k) for k in ("data", "mask_m", "fulldata", "W_lag"))
    if d.get("fixture", False):
        return load_linear_example()
    return generate_data(
        nodes_num=d.n_node, edges_num=d.edge_num, T=d.T, max_lag=d.max_lag,
        n_sample=d.n_sample, missing_rates=[d.missing_rate], device="cpu",
        is_dag=d.is_dag, type=d.type, noise_type=d.noise_type,
        save_dir=d.get("save_dir"))[0][:4]


def standardize(x, train):
    """Fit per-feature statistics using training observations only."""
    count = train.sum((0, 1), keepdim=True)
    if (count < 2).any():
        raise ValueError("Need at least two training observations per feature")
    observed = x.masked_fill(~train, 0)
    mean = observed.sum((0, 1), keepdim=True) / count
    centered = (x - mean).masked_fill(~train, 0)
    std = (centered.square().sum((0, 1), keepdim=True) / (count - 1)).sqrt()
    return mean, std.clamp_min(1e-8)


def scores(truth, prediction):
    def measure(t, p):
        f1, precision, recall = calculate_f1_score_multilag(t, p)
        return dict(f1=f1, precision=precision, recall=recall,
                    **count_accuracy_multilag(t, p))
    truth, prediction = truth.bool().cpu(), prediction.bool().cpu()
    result = {"all_lags": measure(truth, prediction)}
    for i in range(len(truth)):
        result[f"lag_{i+1}"] = measure(truth[i:i+1], prediction[i:i+1])
    result["summary_or"] = measure(truth.any(0, keepdim=True), prediction.any(0, keepdim=True))
    return result


def run(cfg):
    if not cfg.data.data_dir:
        d = cfg.data
        if d.type not in ("LR", "TANH", "SIN") or d.noise_type not in ("gaussian", "laplace", "uniform"):
            raise ValueError("Unsupported mechanism or noise_type")
        if not 0 < d.max_lag < d.T or not 0 <= d.missing_rate <= (d.T - d.max_lag) / d.T:
            raise ValueError("Need a complete lag window. Reduce missing_rate or max_lag.")
    seed_all(cfg.experiment.seed)
    x, mask, full, graph = load_inputs(cfg)
    x, mask, full = x.float(), mask.bool(), full.float()
    lag = cfg.data.max_lag
    if x.ndim != 3 or mask.shape != x.shape or full.shape != x.shape:
        raise ValueError("Data, mask and complete reference must have shape [N,T,d]")
    n, steps, d = x.shape
    if graph.shape != (lag, d, d) or not ((graph == 0) | (graph == 1)).all():
        raise ValueError("Expected a binary [max_lag,d,d] truth tensor. Check --max_lag.")
    if not 1 <= lag < steps or mask[:, :lag].any():
        raise ValueError("Need 1 <= max_lag < T and complete first max_lag time steps")
    if not torch.isfinite(x[~mask]).all() or not torch.isfinite(full).all():
        raise ValueError("Nonfinite observation or reference value")
    x = x.masked_fill(mask, torch.nan)
    cfg.data.update({"n_sample": n, "T": steps, "n_node": d,
                     "missing_rate": mask.double().mean().item(), "edge_num": int(graph[0].sum())})
    early = cfg.early_stop
    val = build_validation_mask(x, None, lag, early.validation_fraction if early.enabled else 0,
                                early.get("seed", cfg.experiment.seed + 17))
    mean, std = standardize(x, ~(mask | val))
    normalized, reference = (x - mean) / std, (full - mean) / std
    output = Path(cfg.logging.log_dir) / (cfg.experiment.name + "_" +
                                          datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True)
    logger = get_logger(str(output / "training.log"), cfg.logging.level, name="retimecausal")
    logger.info("scaling=train_observed missing=%.4f validation_count=%d", mask.float().mean(), val.sum())
    logger.info("Config:\n%s", OmegaConf.to_yaml(cfg))
    OmegaConf.save(cfg, output / "config.yaml")
    seed_all(cfg.experiment.seed)
    dataset = loadDataset(normalized, mask, reference, cfg.training.batch_size)
    loader = DataLoader(dataset, batch_size=None, shuffle=True)
    model = ReTimeCausal(cfg)
    # Reference values are used for diagnostic errors only. Score graph truth after fit.
    prediction, _ = model.fit(normalized, None, loader, logger, validation_mask=val)
    prediction = prediction.detach().cpu()
    result = dict(scaling="train_observed", seed=cfg.experiment.seed, device=str(model.device),
                  torch_version=str(torch.__version__), selection=model.selection,
                  selected_epoch=model.selected_epoch,
                  missing_rate=mask.float().mean().item(), validation_count=val.sum().item(),
                  scores=scores(graph, prediction))
    for key, value in result["scores"].items():
        logger.info("%s F1=%.5f SHD=%d predicted=%d", key, value["f1"], value["shd"], value["pred_size"])
    result["versions"] = {pkg: version(pkg) for pkg in
                          ("numpy", "scipy", "scikit-learn", "igraph", "statsmodels", "omegaconf")}
    result["input_sha256"] = {
        name: hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
        for name, t in (("full", full), ("mask", mask), ("truth", graph), ("validation", val))
    }
    torch.save(prediction, output / "graph.pt")
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    logger.info("Saved outputs to %s", output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Use YAML for fresh data or --data_dir")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--type", choices=["LR", "SIN", "TANH"])
    parser.add_argument("--noise_type", choices=["gaussian", "laplace", "uniform"])
    parser.add_argument("--data_dir")
    parser.add_argument("--missing_rate", type=float)
    for name in ["n_node", "T", "max_lag", "edge_num", "epochs", "gpu_id", "seed"]:
        parser.add_argument("--" + name, type=int)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config or ROOT / "config/linear.yaml")
    fields = ("type", "noise_type", "n_node", "T", "max_lag", "edge_num", "missing_rate", "data_dir")
    overrides = {k: getattr(args, k) for k in fields if getattr(args, k) is not None}
    if not args.config and not overrides:
        cfg.data.fixture = True
        cfg.experiment.name = "fixed_linear"
    for k, v in overrides.items():
        cfg.data[k] = v
    for k in ("seed", "gpu_id", "device"):
        if getattr(args, k) is not None:
            cfg.experiment[k] = getattr(args, k)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if cfg.training.epochs < 1:
        parser.error("epochs must be positive")
    if cfg.experiment.device == "cpu" or (cfg.experiment.device == "auto" and not torch.cuda.is_available()):
        torch.set_num_threads(min(2, torch.get_num_threads()))
    run(cfg)


if __name__ == "__main__":
    main()
