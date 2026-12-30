"""Small checks of the alternating updates in Algorithm 1."""
import contextlib
import io
import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from data import loadDataset
from examples.run_synthetic import ROOT, seed_all
from retimecausal import ReTimeCausal
from retimecausal.em import em_imputation_quicker
from retimecausal.dynotears import modified_dynotears_nonlinear


class MethodTests(unittest.TestCase):
    def setUp(self):
        seed_all(42)

    def test_imputation_uses_directed_parents_and_preserves_observations(self):
        x = torch.tensor([[[2., 7.], [3., 9.], [4., float("nan")], [5., float("nan")]]])
        # The only parent of variable 1 is variable 0 two steps earlier.
        graph = torch.zeros(2, 2, 2)
        graph[1, 0, 1] = 1
        predictor = torch.nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            predictor.weight.fill_(1.)
        args = (x, graph, x.isnan(), [predictor, predictor], None, None, 2, "cpu")
        filled = em_imputation_quicker(*args, train=False)
        torch.testing.assert_close(filled[0, 2:, 1], torch.tensor([2., 3.]))
        torch.testing.assert_close(filled[x.isfinite()], x[x.isfinite()])
        noisy, mean = em_imputation_quicker(
            *args, train=False, type="TANH", noise_type="laplace", return_deterministic=True)
        torch.testing.assert_close(mean, filled)
        torch.testing.assert_close(noisy[x.isfinite()], x[x.isfinite()])
        self.assertFalse(torch.equal(noisy, mean))

    def test_pruned_graph_guides_next_imputation(self):
        cfg = OmegaConf.load(ROOT / "config/linear.yaml")
        cfg.experiment.device = "cpu"
        cfg.data.max_lag = 2
        cfg.training.epochs = 2
        cfg.early_stop.enabled = False
        x = torch.randn(4, 8, 2)
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[:, 3, 1] = True
        obs = x.masked_fill(mask, torch.nan)
        batches = DataLoader(loadDataset(obs, mask, x, 4), batch_size=None)
        weights = torch.zeros(2, 2, 2)
        weights[0, 0, 1] = 1.
        weights[1, 1, 0] = 1.
        pruned = torch.zeros_like(weights)
        pruned[1, 1, 0] = 1.
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            impute = stack.enter_context(patch(
                "retimecausal.pipeline.em_imputation_quicker", wraps=em_imputation_quicker))
            stack.enter_context(patch("retimecausal.pipeline.dynotears", return_value=weights))
            prune = stack.enter_context(patch(
                "retimecausal.pipeline.graph_prunned_by_coef_multilag", return_value=pruned))
            ReTimeCausal(cfg).fit(obs, None, batches)
        self.assertEqual(impute.call_count, 2)
        torch.testing.assert_close(prune.call_args_list[0].args[1].float(), weights)
        torch.testing.assert_close(impute.call_args_list[1].args[1], pruned)

    def test_rff_projects_each_lag_back_to_input_space(self):
        x = torch.randn(5, 12, 3)
        weights = modified_dynotears_nonlinear(
            x, max_lag=2, n_components=16, max_iter=5, gamma=.05, lambda_a=.0001)
        self.assertEqual(weights.shape, (2, 3, 3))
        self.assertTrue(weights.isfinite().all())
        self.assertFalse(torch.allclose(weights[0], weights[1]))


if __name__ == "__main__":
    unittest.main()
