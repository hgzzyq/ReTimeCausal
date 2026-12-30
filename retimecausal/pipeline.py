import math

import torch
import torch.optim as optim
from omegaconf import OmegaConf

from .em import FunctionF, em_imputation_quicker
from .dynotears import dynotears, modified_dynotears_nonlinear
from .pruning import graph_prunned_by_coef_multilag, gpu_cam_pruning_multilag
from .evaluate import (count_accuracy_dig, calculate_f1_score,
                        count_accuracy_multilag, calculate_f1_score_multilag)


def build_validation_mask(data, dataloader, max_lag, val_fraction, seed):
    """Build a fixed held-out mask from originally observed entries."""
    if val_fraction <= 0:
        return torch.zeros(data.shape, dtype=torch.bool)

    dataset = getattr(dataloader, "dataset", None)
    if dataset is not None and hasattr(dataset, "mask"):
        miss_mask = dataset.mask.detach().bool().cpu()
    else:
        miss_mask = torch.isnan(data).detach().bool().cpu()

    finite_mask = torch.isfinite(data.detach().cpu())
    observed_mask = (~miss_mask) & finite_mask
    if max_lag > 0:
        observed_mask[:, :max_lag, :] = False

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    random_scores = torch.rand(observed_mask.shape, generator=generator)
    return (random_scores < float(val_fraction)) & observed_mask


def _unpack_batch(batch):
    if len(batch) == 4:
        batch_miss_data, batch_miss_mask, batch_full_data, batch_indices = batch
        return batch_miss_data, batch_miss_mask, batch_full_data, batch_indices
    if len(batch) == 3:
        batch_miss_data, batch_miss_mask, batch_full_data = batch
        return batch_miss_data, batch_miss_mask, batch_full_data, None
    raise ValueError(f"Expected dataloader batch with 3 or 4 items, got {len(batch)}")


def _clamp_noise_scale(scale, dtype, device, noise_scale_min, noise_scale_max):
    scale = torch.as_tensor(scale, dtype=dtype, device=device).clamp_min(float(noise_scale_min))
    if noise_scale_max is not None:
        scale = scale.clamp_max(float(noise_scale_max))
    return scale


def _validation_observed_nll(context_data, target_data, target_mask, graph, models,
                             noise_vars, max_lag, device, noise_type, noise_scale,
                             learn_noise, noise_scale_min, noise_scale_max):
    """Mean held-out observed negative log-likelihood under current graph."""
    context_data = context_data.to(device)
    target_data = target_data.to(device)
    target_mask = target_mask.to(device).bool()
    graph = graph.to(device)

    _, _, n = context_data.shape
    total_nll = 0.0
    total_count = 0

    with torch.no_grad():
        for i in range(n):
            valid_mask = target_mask[:, max_lag:, i]
            valid_indices = torch.nonzero(valid_mask, as_tuple=False)
            if len(valid_indices) == 0:
                continue

            batch_idx = valid_indices[:, 0]
            time_idx = valid_indices[:, 1] + max_lag
            num_valid = len(valid_indices)
            pa_values = torch.zeros(num_valid, n * max_lag, device=device)

            for tau in range(max_lag):
                time_lag = time_idx - 1 - tau
                parent_vals = context_data[batch_idx, time_lag, :]
                parent_mask = graph[tau, :, i]
                pa_values[:, tau * n:(tau + 1) * n] = parent_vals * parent_mask

            targets = target_data[batch_idx, time_idx, i]
            predictions = models[i](pa_values).squeeze(-1)
            residuals = targets - predictions
            scale_value = noise_vars[i] if learn_noise else noise_scale
            scale = _clamp_noise_scale(scale_value, context_data.dtype, device,
                                       noise_scale_min, noise_scale_max)

            if noise_type == "laplace":
                nll = torch.abs(residuals) / scale + torch.log(2.0 * scale)
            elif noise_type == "gaussian":
                nll = 0.5 * (residuals / scale) ** 2 + torch.log(scale)
                nll = nll + 0.5 * math.log(2.0 * math.pi)
            elif noise_type == "uniform":
                outside = (torch.abs(residuals) - scale).clamp_min(0.0)
                nll = torch.log(2.0 * scale) + (outside / scale) ** 2
            else:
                raise ValueError(f"Unsupported noise_type: {noise_type}")

            total_nll += nll.sum().item()
            total_count += num_valid

    if total_count == 0:
        return float("inf"), 0
    return total_nll / total_count, total_count


def _graph_support_change(current_graph, previous_graph):
    if previous_graph is None:
        return 1.0
    current = current_graph.detach().bool()
    previous = previous_graph.detach().bool().to(current.device)
    union = torch.logical_or(current, previous).sum().item()
    if union == 0:
        return 0.0
    diff = torch.logical_xor(current, previous).sum().item()
    return diff / union


def _normalized_ebic_penalty(edge_count, val_count, max_lag, n, df_per_edge, ebic_gamma, ebic_weight):
    if val_count <= 0 or edge_count <= 0:
        return 0.0
    candidate_edges = max(max_lag * n * n, 2)
    sample_size = max(val_count, 2)
    df = edge_count * float(df_per_edge)
    penalty = df * (math.log(sample_size) + 2.0 * float(ebic_gamma) * math.log(candidate_edges))
    return float(ebic_weight) * penalty / sample_size


class ReTimeCausal:
    """ReTimeCausal: EM + dynotears 迭代式多变量时序因果发现."""

    def __init__(self, config):
        self.cfg = config if isinstance(config, OmegaConf) else OmegaConf.create(config)
        device_str = self.cfg.experiment.device
        if device_str == "auto":
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
        if device_str == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable. Use --device cpu or --device auto.")
            gpu_id = self.cfg.experiment.get("gpu_id", 0)
            if not 0 <= gpu_id < torch.cuda.device_count():
                raise ValueError(f"Invalid GPU index {gpu_id}. Try --gpu_id 0.")
            device_str = f"cuda:{gpu_id}"
            torch.cuda.set_device(gpu_id)
        self.device = torch.device(device_str)

    def fit(self, data, W_lag, dataloader, logger=None, *, validation_mask=None):
        """运行 ReTimeCausal 训练循环, 返回 (selected_graph, best_graph)."""
        cfg = self.cfg
        _, T, n = data.shape
        max_lag = W_lag.shape[0] if W_lag is not None else cfg.data.max_lag

        data_type = cfg.data.type
        lambda_a = cfg.dynotears.lambda_a
        a_threshold = cfg.pruning.a_threshold
        prun_threshold = cfg.pruning.prun_threshold
        cut_off = cfg.pruning.cut_off
        num_basis = cfg.pruning.num_basis
        dy_max_iter = cfg.dynotears.max_iter
        em_lr = cfg.em.lr
        dy_lr = cfg.dynotears.lr
        alpha = cfg.training.alpha
        noise_scale = cfg.em.noise_scale
        learn_noise = cfg.em.get("learn_noise", False)
        noise_ema_alpha = cfg.em.get("noise_ema_alpha", 0.95)
        noise_scale_min = cfg.em.get("noise_scale_min", 1e-6)
        noise_scale_max = cfg.em.get("noise_scale_max", None)
        noise_residual_clip = cfg.em.get("noise_residual_clip", None)
        epochs = cfg.training.epochs
        if epochs < 1:
            raise ValueError("epochs must be positive")
        noise_type = cfg.em.noise_type

        early_cfg = cfg.get("early_stop", {})
        early_enabled = early_cfg.get("enabled", True)
        val_fraction = early_cfg.get("validation_fraction", 0.1)
        val_seed = early_cfg.get("seed", cfg.experiment.seed + 17)
        early_patience = early_cfg.get("patience", 30)
        early_min_epochs = early_cfg.get("min_epochs", 10)
        early_min_delta = early_cfg.get("min_delta", 1e-4)
        ebic_gamma = early_cfg.get("ebic_gamma", 0.5)
        ebic_weight = early_cfg.get("ebic_weight", 1.0)
        default_df = num_basis if data_type != "LR" else 1.0
        df_per_edge = early_cfg.get("df_per_edge", default_df)
        if df_per_edge is None:
            df_per_edge = default_df
        stability_weight = early_cfg.get("stability_weight", 0.1)
        stability_window = early_cfg.get("stability_window", 5)
        stability_tol = early_cfg.get("stability_tol", 0.05)
        require_stable_stop = early_cfg.get("require_stable_stop", True)
        stability_grace = early_cfg.get("stability_grace", early_patience)

        def log(msg):
            if logger:
                logger.info(msg)
            else:
                print(msg)

        if validation_mask is None:
            validation_mask = build_validation_mask(
                data, dataloader, max_lag, val_fraction if early_enabled else 0, val_seed)
        else:
            validation_mask = validation_mask.detach().bool().cpu()
            if validation_mask.shape != data.shape:
                raise ValueError("validation_mask must match data.shape")
            if validation_mask[:, :max_lag].any() or not torch.isfinite(data.detach().cpu()[validation_mask]).all():
                raise ValueError("Validation must exclude missing values and the initial history")
            if not early_enabled and validation_mask.any():
                raise ValueError("Validation requires early_stop.enabled=true")
        validation_count = int(validation_mask.sum().item())
        if early_enabled and validation_count == 0:
            log("  warning: validation_fraction produced no held-out observed values; validation early stopping is disabled.")
            early_enabled = False

        log(f"ReTimeCausal: data_type={data_type}, max_lag={max_lag}, n={n}, T={T}")
        log(f"  lambda_a={lambda_a}, a_threshold={a_threshold}, prun_threshold={prun_threshold}")
        log(f"  alpha={alpha}, device={self.device}")
        log(f"  noise_type={noise_type}, noise_scale={noise_scale}, learn_noise={learn_noise}")
        if learn_noise:
            log(f"  noise_ema_alpha={noise_ema_alpha}, noise_scale_min={noise_scale_min}, "
                f"noise_scale_max={noise_scale_max}, noise_residual_clip={noise_residual_clip}")
        log(f"  early_stop=val_ebic_stability enabled={early_enabled}, val_fraction={val_fraction}, "
            f"val_count={validation_count}, patience={early_patience}, min_epochs={early_min_epochs}")

        causal_graph = torch.ones((max_lag, n, n), device=self.device)

        models = [FunctionF(max_lag * n).to(self.device) for _ in range(n)]
        optimizers = [optim.Adam(m.parameters(), lr=em_lr,
                                 weight_decay=cfg.em.weight_decay) for m in models]
        noise_vars = torch.full((n,), float(noise_scale), device=self.device)
        if noise_scale_max is not None:
            noise_vars = noise_vars.clamp_max(float(noise_scale_max))
        noise_vars = noise_vars.clamp_min(float(noise_scale_min))

        prev_graph = torch.zeros((max_lag, n, n), device=self.device)
        prev_causal_graph = None

        best_score = float("inf")
        best_epoch = 0
        best_graph = None
        patience_counter = 0
        stability_history = []

        for epoch in range(1, epochs + 1):
            total_train_mse = 0.0
            total_train_mae = 0.0
            train_metric_batches = 0
            graph = torch.zeros((max_lag, n, n), device=self.device)
            all_filled_data_list = []
            all_context_data_list = []
            all_val_target_list = []
            all_val_mask_list = []

            for batch in dataloader:
                batch_miss_data, batch_missM, batch_full_data, batch_indices = _unpack_batch(batch)
                batch_miss_data = batch_miss_data.float().to(self.device)
                batch_missM = batch_missM.bool().to(self.device)
                batch_full_data = batch_full_data.float().to(self.device)

                if early_enabled:
                    if batch_indices is None:
                        raise ValueError("Fixed validation requires sample indices as the fourth batch item. "
                                         "Return global indices or disable early stopping.")
                    batch_val_mask = validation_mask[batch_indices.long().cpu()].to(self.device)
                else:
                    batch_val_mask = torch.zeros_like(batch_missM, dtype=torch.bool)

                train_mask = batch_missM | batch_val_mask
                train_data = batch_miss_data.masked_fill(train_mask, torch.nan)

                filled_data, noise_vars, deterministic_data = em_imputation_quicker(
                    train_data, causal_graph.float(), train_mask,
                    models, optimizers, noise_vars, max_lag, self.device,
                    type=data_type, noise_type=noise_type, noise_scale=noise_scale,
                    learn_noise=learn_noise, noise_ema_alpha=noise_ema_alpha,
                    noise_scale_min=noise_scale_min, noise_scale_max=noise_scale_max,
                    noise_residual_clip=noise_residual_clip, return_deterministic=True
                )

                if data_type == "LR":
                    graph += dynotears(
                        filled_data, lambda_a=lambda_a, max_iter=dy_max_iter,
                        max_lag=max_lag, lr=dy_lr).to(self.device)
                else:
                    graph += modified_dynotears_nonlinear(
                        filled_data, lambda_a=lambda_a,
                        max_lag=max_lag, max_iter=dy_max_iter, lr=dy_lr,
                        gamma=cfg.dynotears.nonlinear_gamma,
                        n_components=cfg.dynotears.nonlinear_n_components
                    ).to(self.device)

                if batch_missM.any():
                    total_train_mse += ((filled_data - batch_full_data) ** 2)[batch_missM].mean().item()
                    total_train_mae += (filled_data - batch_full_data).abs()[batch_missM].mean().item()
                    train_metric_batches += 1

                all_filled_data_list.append(filled_data.detach().cpu())
                all_context_data_list.append(deterministic_data.detach().cpu())
                all_val_target_list.append(batch_miss_data.detach().cpu())
                all_val_mask_list.append(batch_val_mask.detach().cpu())

            all_filled_data_epoch = torch.cat(all_filled_data_list, dim=0).to(self.device)
            all_context_data_epoch = torch.cat(all_context_data_list, dim=0)
            all_val_target_epoch = torch.cat(all_val_target_list, dim=0)
            all_val_mask_epoch = torch.cat(all_val_mask_list, dim=0)

            n_batches = len(dataloader)
            train_mse = total_train_mse / train_metric_batches if train_metric_batches > 0 else float("nan")
            train_mae = total_train_mae / train_metric_batches if train_metric_batches > 0 else float("nan")
            graph /= n_batches

            if epoch != 1:
                graph = alpha * prev_graph + (1 - alpha) * graph
            prev_graph = graph.clone()

            log(f"Epoch:[{epoch}/{epochs}] train_mse={train_mse:.5f} train_mae={train_mae:.5f}")
            if learn_noise and data_type != "LR":
                log(f"  learned_noise_scale: mean={noise_vars.mean().item():.5f} "
                    f"min={noise_vars.min().item():.5f} max={noise_vars.max().item():.5f}")

            causal_graph = torch.where(torch.abs(graph) > a_threshold, 1, 0)
            normal_graph = causal_graph.clone()

            if data_type == "LR":
                causal_graph = graph_prunned_by_coef_multilag(
                    all_filled_data_epoch, causal_graph, threshold=prun_threshold)
            else:
                causal_graph = torch.as_tensor(
                    gpu_cam_pruning_multilag(
                        all_filled_data_epoch,
                        causal_graph,
                        output=False,
                        cut_off=cut_off,
                        num_basis=num_basis,
                    ),
                    device=self.device,
                    dtype=causal_graph.dtype,
                )

            support_change = _graph_support_change(causal_graph, prev_causal_graph)
            stability_history.append(support_change)
            recent_stability = sum(stability_history[-int(stability_window):]) / min(len(stability_history), int(stability_window))
            edge_count = int(causal_graph.sum().item())

            if W_lag is not None:
                f1_all, _, _ = calculate_f1_score_multilag(W_lag, causal_graph)
                acc_all = count_accuracy_multilag(W_lag, causal_graph)
                log(f"  all_lag: F1={f1_all:.5f} FDR={acc_all['fdr']:.5f} "
                    f"TPR={acc_all['tpr']:.5f} FPR={acc_all['fpr']:.5f} "
                    f"SHD={acc_all['shd']} pred_edges={acc_all['pred_size']}")

                for tau in range(max_lag):
                    acc_norm = count_accuracy_dig(W_lag[tau], normal_graph[tau])
                    f1_norm, _, _ = calculate_f1_score(W_lag[tau], normal_graph[tau])
                    acc_pruned = count_accuracy_dig(W_lag[tau], causal_graph[tau])
                    f1_pruned, _, _ = calculate_f1_score(W_lag[tau], causal_graph[tau])
                    log(f"  W_{tau}_lag: norm F1={f1_norm:.5f} SHD={acc_norm['shd']} pred_edges={acc_norm['pred_size']} | "
                        f"pruned F1={f1_pruned:.5f} SHD={acc_pruned['shd']} pred_edges={acc_pruned['pred_size']} "
                        f"FDR={acc_pruned['fdr']:.5f} TPR={acc_pruned['tpr']:.5f}")

            if early_enabled:
                val_nll, val_count = _validation_observed_nll(
                    all_context_data_epoch, all_val_target_epoch, all_val_mask_epoch,
                    causal_graph, models, noise_vars, max_lag, self.device,
                    noise_type, noise_scale, learn_noise, noise_scale_min, noise_scale_max)
                ebic_penalty = _normalized_ebic_penalty(
                    edge_count, val_count, max_lag, n, df_per_edge, ebic_gamma, ebic_weight)
                stability_penalty = float(stability_weight) * support_change
                early_score = val_nll + ebic_penalty + stability_penalty
                log(f"  early_stop: score={early_score:.5f} val_nll={val_nll:.5f} "
                    f"ebic={ebic_penalty:.5f} stability={support_change:.5f} "
                    f"recent_stability={recent_stability:.5f} pred_edges={edge_count} val_count={val_count}")

                if early_score < best_score - float(early_min_delta):
                    best_score = early_score
                    best_epoch = epoch
                    best_graph = causal_graph.clone()
                    patience_counter = 0
                    log(f"  new best validation score={best_score:.5f} at epoch {best_epoch}")
                else:
                    patience_counter += 1

                stable_ready = (len(stability_history) >= int(stability_window)
                                and recent_stability <= float(stability_tol))
                grace_ready = patience_counter >= int(early_patience) + int(stability_grace)
                if (epoch >= int(early_min_epochs) and patience_counter >= int(early_patience)
                        and (not require_stable_stop or stable_ready or grace_ready)):
                    reason = "stable" if stable_ready else "patience_grace"
                    log(f"Early stopping at epoch {epoch}: best_epoch={best_epoch}, "
                        f"best_score={best_score:.5f}, reason={reason}")
                    break

            prev_causal_graph = causal_graph.clone()

            lambda_a_inc = cfg.training.get("lambda_a_increment", 0.001)
            lambda_a_max = cfg.training.get("lambda_a_max", 0.1)
            lambda_a = min(lambda_a_max, lambda_a + lambda_a_inc)

        selected_graph = best_graph if best_graph is not None else causal_graph
        if best_graph is not None:
            log(f"Selected graph from epoch {best_epoch} with validation score={best_score:.5f}")
        self.selected_epoch = best_epoch if best_graph is not None else epoch
        self.selection = "validation" if best_graph is not None else "last"
        return selected_graph, best_graph
