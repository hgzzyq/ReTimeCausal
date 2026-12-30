# ReTimeCausal

ReTimeCausal learns lagged causal graphs from incomplete time series. It alternates between filling missing values using the current graph and learning a new graph from the completed data.

[ICML 2026](https://proceedings.mlr.press/v306/li26cj.html) · [arXiv](https://arxiv.org/abs/2507.03310v2) · [Method and usage](docs/usage.md) · [BibTeX](CITATION.bib) · [MIT license](LICENSE)

## Quick start

In a fresh Python 3.12 environment, run the following commands.

```bash
git clone https://github.com/hgzzyq/ReTimeCausal.git
cd ReTimeCausal
python -m pip install -e .
python examples/run_synthetic.py --device cpu
```

The bundled example trains from scratch on 20 variables with one lag and 80% missing values. Our CPU run recovered all 20 true edges with one false positive (**F1 0.976**, **SHD 1**). Scores may vary by environment.

Open the newest folder in `logs/` for `metrics.json`, the lagged graph `graph.pt`, the config and the training log. An entry `graph[k, j, i] = 1` represents the edge `j(t − k − 1) → i(t)`.

## More examples

```bash
# Generate new linear data
python examples/run_synthetic.py --config config/linear.yaml

# TANH, 80% missing, seed 42 (validation-selected F1 0.843 on our CPU run)
python examples/run_synthetic.py --config config/nonlinear.yaml --n_node 20 --edge_num 40 --epochs 10 --device cpu
```

## Citation

If you use ReTimeCausal in your research, please cite [our ICML 2026 paper](https://proceedings.mlr.press/v306/li26cj.html).

```bibtex
@inproceedings{li2026causaldiscoveryirregularlytime,
  title     = {Causal Discovery for Irregularly Time Series with Consistency Guarantees},
  author    = {Li, Weihong and Li, Baohong and Wu, Anpeng and Li, Zhihan and Ma, Ming and Yin, Keting and Kuang, Kun},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {67973--67999},
  publisher = {PMLR},
  year      = {2026},
  url       = {https://proceedings.mlr.press/v306/li26cj.html}
}
```
