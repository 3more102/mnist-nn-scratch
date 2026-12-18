"""Offline evaluation of checkpoints whose fitted pixel scaling differs."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import data
import evaluate
from nn import build_model, save_checkpoint


class EvaluationNormalization(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.dataset = str(root / "data.npz")
        self.checkpoint = str(root / "model.npz")
        # The local training split's mean is around 0.8; the checkpoint
        # separates test samples at its fitted mean, 0.2.
        np.savez(self.dataset, x_train=np.array([[[190]], [[230]]], dtype=np.uint8),
                 y_train=[0, 1], x_test=np.array([[[26]], [[77]]], dtype=np.uint8),
                 y_test=[0, 1])
        self.config = {"arch": "mlp", "input_dim": 1, "hidden": [], "num_classes": 2}
        self.model = build_model(self.config)
        weights, bias = [p for p, _ in self.model.parameters()]
        weights[:] = [[-1, 1]]
        bias[:] = 0

    def run_eval(self, **extra):
        save_checkpoint(self.checkpoint, self.model, self.config,
                        {"seed": 1, "val_size": 0, **extra})
        real_load = data.load
        out = io.StringIO()
        with patch.object(sys, "argv", ["evaluate.py", "--checkpoint", self.checkpoint]), \
             patch.object(data, "load", side_effect=lambda **kw: real_load(self.dataset, **kw)), \
             contextlib.redirect_stdout(out):
            evaluate.main()
        return out.getvalue()

    def test_report_uses_checkpoint_scaling(self):
        self.assertIn("test accuracy 100.00%  (0 errors / 2)",
                      self.run_eval(mean=0.2, std=0.1))

    def test_reports_legacy_fallback_without_stats(self):
        self.assertIn("test accuracy 50.00%  (1 errors / 2)", self.run_eval())

    def test_test_time_fill_matches_fitted_scaling(self):
        d = data.load(self.dataset, val_size=0, normalization=(0.2, 0.1))
        self.assertAlmostEqual(d["fill"], -2.0)
        np.testing.assert_allclose(d["x_test"][:, 0],
                                   (np.array([26, 77]) / 255 - 0.2) / 0.1,
                                   atol=3e-7)

    def test_invalid_fitted_scaling_is_not_used(self):
        for mean, std in ((0.2, 0), (0.2, -1), (np.nan, 0.1), (0.2, np.inf)):
            with self.subTest(mean=mean, std=std):
                with self.assertRaisesRegex(SystemExit, "checkpoint normalization"):
                    self.run_eval(mean=mean, std=std)


if __name__ == "__main__":
    unittest.main()
