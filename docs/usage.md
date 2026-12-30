# Running synthetic experiments

Run the following commands from the repository root after [installation](../README.md#quick-start).

## How the implementation follows the paper

ReTimeCausal jointly fits all configured lags and follows the alternating structure in Algorithm 1 of [Causal Discovery for Irregularly Time Series with Consistency Guarantees](https://arxiv.org/abs/2507.03310v2). The supplied experiments cover synthetic data. They do not reproduce every paper table, the baseline suite, real-data preprocessing or SID.

| Stage | Implementation |
|---|---|
| Imputation (§4.1) | [em.py](../retimecausal/em.py) uses the current lagged graph to mask inputs to each variable's three-layer network. It fills gaps in time order, preserves observations and fits the networks on observed training targets. |
| Noise (§4.3, Appendix G.2.1) | The nonlinear example draws Laplace noise with a per-variable scale estimated from residuals. This follows the appendix's parametric option. It differs from direct empirical residual resampling in §4.3. The noisy values enter graph learning, while the conditional means supply the next prediction's history. |
| Regression (§4.2, Appendix C) | [dynotears.py](../retimecausal/dynotears.py) fits sparse linear coefficients or RBF random Fourier features with an L1 penalty. The nonlinear path projects feature weights back through the fixed random-weight matrix. Each batch uses half the summed squared error divided by its target row count, so regularization values depend on this scaling. |
| Graph update (§4.4, Appendix D) | [pipeline.py](../retimecausal/pipeline.py) averages batch weights, smooths them from the second epoch, thresholds their magnitudes and feeds the pruned graph into the next round. [pruning.py](../retimecausal/pruning.py) uses refitted linear coefficients or a spline additive model with joint lagged candidates and FDR-corrected block tests. |
| Selection | The example configs use validation-based graph selection as an implementation choice. Set `early_stop.enabled: false` to use the last graph as in Algorithm 1. The runner saves the graph. It does not export the fitted neural networks. |

## Choose an experiment

| Goal | Command |
|---|---|
| Repeat the bundled one-lag run | `python examples/run_synthetic.py --device cpu` |
| Draw a new linear example | `python examples/run_synthetic.py --config config/linear.yaml --seed 42` |
| Repeat the short TANH example (20 variables, 80% missing) | `python examples/run_synthetic.py --config config/nonlinear.yaml --n_node 20 --edge_num 40 --epochs 10 --device cpu` |
| Run the larger TANH example on the first visible CUDA device | `python examples/run_synthetic.py --config config/nonlinear.yaml --device cuda --gpu_id 0` |
| Check input files, preprocessing, metrics and lag behavior | `python -m unittest discover -s tests -v` |

With no config or data overrides, the CLI loads `benchmarks/lr20_lag1.npz`. It contains 500 linear sequences of length 50, a missingness mask and a binary lagged graph. The runner verifies the file checksum before training. Passing a config or changing data parameters requests generated data unless a tensor directory is specified. Data generation runs on CPU. The runner seeds Python, NumPy, igraph and PyTorch and resets the model seed after data generation. Use `--device auto` for CUDA when available and CPU otherwise. Use `--epochs` for a shorter smoke test. The default nonlinear YAML draws Gaussian data noise and injects Laplace noise during imputation. The `--noise_type` option controls data generation only.

## Training and metrics

The 10-epoch TANH example is a quick demonstration. On our CPU run the validation rule chose epoch 9, with 35 true positives, 8 false positives and 5 missed edges (F1 0.843, SHD 13). Results can vary with the environment and seed.

The runner holds out a fixed sample of the observed entries after the first L steps when validation is enabled. It estimates each variable's mean and standard deviation from the remaining training observations. Missing entries and held-out observations are excluded. The model selects an epoch by validation negative log-likelihood with EBIC and graph-stability penalties. Disabling early stopping returns the last graph. Graph truth is scored after fitting. The complete synthetic series supplies diagnostic imputation errors.

Each run creates a new directory under `logs/` with `config.yaml`, `training.log`, `graph.pt` and `metrics.json`. The JSON records the selection rule, epoch, device, versions, input fingerprints, normalization and scores. You can override `logging.log_dir` in the config.

- `all_lags` counts each (lag, source, target) triple separately and pools edge counts before computing F1.
- `lag_1`, `lag_2`, etc. score individual time lags. Lag 1 corresponds to tensor index 0.
- `summary_or` takes a logical OR over lags for each ordered pair before scoring. An edge at the wrong lag can still be correct on this summary graph.
- SHD is the size of the directed edge-set symmetric difference. Self-lags are eligible, including in the denominator for FPR.

## Repository layout

- `retimecausal/pipeline.py` coordinates imputation, sparse regression, pruning and graph selection.
- `retimecausal/em.py` fits one neural predictor per variable.
- `retimecausal/dynotears.py` implements linear and RFF regressions.
- `retimecausal/pruning.py` implements linear and spline-based pruning.
- `retimecausal/evaluate.py` computes the edge metrics.
- `data/`, `config/` and `benchmarks/` contain the synthetic generator, example settings and fixed inputs.

## Data Format

The pipeline expects data on a discrete time grid. Irregular or asynchronous observations should first be placed on a sufficiently fine grid. Mark unobserved entries in the missingness mask.

The tensors used by the training code have the following shapes:

```text
miss_data : [n_sample, T, n_node]   # observed values, NaN at missing entries
mask_m    : [n_sample, T, n_node]   # True means missing
fulldata  : [n_sample, T, n_node]   # complete data, used for synthetic evaluation
W_lag     : [max_lag, n_node, n_node]
```

The synthetic runner expects the first L observations of every variable to be present. It requires the full series and binary truth for benchmark scoring. Set `--max_lag` to the first dimension of W_lag when loading pre-generated data.

## Using Pre-generated Data

You can point the runner to a directory containing:

```text
fulldata.pt
data.pt
mask_m.pt
W_lag.pt
```

Then run:

```bash
python examples/run_synthetic.py \
  --config config/linear.yaml \
  --data_dir ./path/to/dataset
```

The script will load the tensors, normalize the observed values, train ReTimeCausal, and report the final graph metrics.

## Using the Python API

To run the same preprocessing and selection pipeline from the checkout, use the example helper. For the lower-level `ReTimeCausal.fit` API, prepare inputs and validation statistics as in `examples/run_synthetic.py`. When using validation, each custom loader batch must return the global sample indices as its fourth item so the held-out entries stay fixed across epochs. The bundled `loadDataset` already supplies them.

```python
from omegaconf import OmegaConf
from examples.run_synthetic import run

cfg = OmegaConf.load("config/linear.yaml")
cfg.experiment.device = "cpu"
cfg.data.fixture = True
result = run(cfg)
print(result["scores"]["all_lags"])
```

## Notes

- `data.type: "LR"` uses linear sparse lagged regression.
- `data.type: "SIN"` and `data.type: "TANH"` use nonlinear RBF Random Fourier Feature regression.
- `max_lag` controls how many previous time steps can be candidate causes.
- `a_threshold` binarizes continuous graph weights.
- `prun_threshold` is used by linear coefficient pruning.
- `cut_off` is used by nonlinear GAM/CAM-style significance pruning.
