import unittest
from unittest.mock import Mock, patch
import tempfile
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf
from examples.run_synthetic import ROOT, standardize, seed_all, load_linear_example, scores, run
from data import generate_data
from retimecausal.pipeline import ReTimeCausal, build_validation_mask
from retimecausal.em import em_imputation_quicker
from retimecausal.evaluate import count_accuracy_dig, count_accuracy_multilag


class Reproduction(unittest.TestCase):
    def test_bundled_linear_example(self):
        x, mask, full, graph = load_linear_example()
        self.assertEqual(tuple(full.shape), (500, 50, 20))
        self.assertEqual(tuple(graph.shape), (1, 20, 20))
        self.assertEqual(int(graph.sum()), 20)
        self.assertAlmostEqual(mask.double().mean().item(), 0.8)
        self.assertTrue(torch.equal(mask, x.isnan()))
        self.assertFalse(mask[:, :1].any())

    def test_fit_statistics_do_not_see_missing_or_validation_values(self):
        x = torch.tensor([1., 2., 3., 4., 5.]).reshape(1, 5, 1)
        train = x <= 3
        changed = x.clone()
        changed[0, 3:] = torch.tensor([[2000.], [float("nan")]])
        before = standardize(x, train)
        after = standardize(changed, train)
        self.assertEqual([v.item() for v in before], [2., 1.])
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b)

    def test_fixed_validation(self):
        seed_all(42)
        x, m, *_ = generate_data(5, 5, 12, 2, 3, [.6], "cpu", False, "LR", "gaussian")[0]
        v = build_validation_mask(x, None, 2, .1, 59)
        self.assertTrue(torch.equal(v, build_validation_mask(x, None, 2, .1, 59)))
        self.assertTrue(v.any())
        self.assertFalse((v & m).any())
        self.assertFalse(v[:, :2].any())

    def test_validation_requires_stable_sample_indices(self):
        cfg = OmegaConf.load(ROOT / "config/nonlinear.yaml")
        cfg.experiment.device = "cpu"
        cfg.early_stop.validation_fraction = 0.5
        x = torch.zeros(4, 12, 3)
        batches = [(x, x.isnan(), x)]
        with self.assertRaisesRegex(ValueError, "sample indices"):
            ReTimeCausal(cfg).fit(x, None, batches, logger=Mock())

    def test_nonlinear_training_excludes_hidden_and_validation_values(self):
        cfg = OmegaConf.load(ROOT / "config/nonlinear.yaml")
        cfg.experiment.device = "cpu"
        cfg.training.epochs = 2
        cfg.training.batch_size = 4
        cfg.dynotears.max_iter = 4
        cfg.dynotears.nonlinear_n_components = 12
        cfg.pruning.num_basis = 4
        cfg.logging.level = 2
        seed_all(42)
        x, mask, full, graph = generate_data(
            3, 3, 12, 1, 8, [.3], "cpu", False, "TANH", "gaussian")[0][:4]
        val = build_validation_mask(x, None, 1, cfg.early_stop.validation_fraction,
                                    cfg.early_stop.seed)
        self.assertTrue(val.any() and mask.any())

        def fit(inputs):
            with tempfile.TemporaryDirectory() as out:
                cfg.logging.log_dir = out
                with patch("examples.run_synthetic.load_inputs", return_value=inputs), patch(
                        "retimecausal.pipeline.em_imputation_quicker",
                        wraps=em_imputation_quicker) as em:
                    result = run(cfg)
                pred = torch.load(next(Path(out).glob("*/graph.pt")), weights_only=True)
                batches = [call.args[0] for call in em.call_args_list]
                return result["selected_epoch"], pred, batches

        epoch, pred, batches = fit((x, mask, full, graph))
        changed = full.masked_fill(mask, 10000.)
        other_epoch, other_pred, other_batches = fit((changed, mask, changed, graph))
        self.assertEqual(epoch, other_epoch)
        self.assertTrue(torch.equal(pred, other_pred))
        # Validation targets can affect selection, but must never enter an EM update.
        changed = changed.masked_fill(val, -10000.)
        _, _, val_batches = fit((changed, mask, changed, graph))
        self.assertEqual(len(batches), 4)
        for trial in (other_batches, val_batches):
            self.assertEqual(len(trial), len(batches))
            for original, altered in zip(batches, trial):
                torch.testing.assert_close(original, altered, equal_nan=True)
            self.assertEqual(sum(int(t.isnan().sum()) for t in trial),
                             2 * int((mask | val).sum()))

    def test_rng(self):
        def generate():
            seed_all(42)
            return generate_data(5, 5, 12, 2, 3, [.5], "cpu", False, "LR", "gaussian")[0]
        for x, y in zip(generate(), generate()):
            torch.testing.assert_close(x, y, equal_nan=True)

    def test_wrong_lag(self):
        g = torch.zeros(2, 2, 2, dtype=torch.bool)
        g[0, 0, 1] = True
        out = scores(g, g.flip(0))
        self.assertEqual(out["summary_or"]["f1"], 1.)
        self.assertEqual(out["all_lags"]["f1"], 0.)
        self.assertEqual(out["lag_1"]["shd"], 1)
        self.assertEqual(out["all_lags"]["shd"], 2)

    def test_self_lag_fpr(self):
        ones = torch.ones(2, 2, 2)
        self.assertEqual(count_accuracy_multilag(ones*0, ones)["fpr"], 1.)
        self.assertEqual(count_accuracy_dig(ones[0]*0, ones[0])["fpr"], 1.)

    def test_linear_regression_fits_all_lags(self):
        with tempfile.TemporaryDirectory() as output:
            cfg = OmegaConf.load(ROOT / "config/linear.yaml")
            cfg.data.update(dict(n_sample=6, n_node=3, T=10, max_lag=2,
                                 edge_num=3, missing_rate=.2))
            cfg.training.epochs = 1
            cfg.early_stop.enabled = False
            cfg.experiment.device = "cpu"
            cfg.logging.log_dir = output
            cfg.logging.level = 2
            with patch("retimecausal.pipeline.dynotears", return_value=torch.zeros(2, 3, 3)) as reg:
                run(cfg)
                self.assertEqual(reg.call_args.kwargs["max_lag"], 2)
            path = next(Path(output).glob("*/metrics.json"))
            self.assertEqual(json.loads(path.read_text())["selection"], "last")
            self.assertEqual(torch.load(path.parent / "graph.pt", weights_only=True).shape, (2, 3, 3))


if __name__ == "__main__":
    unittest.main()
