"""Check test-time augmentation view counts and probability averaging."""
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from evaluate import predict_probs, tta_probs


class LogitsModel:
    def __init__(self):
        self.calls = 0

    def forward(self, x, training=True):
        assert not training
        self.calls += 1
        return x


class TestTTAViews(unittest.TestCase):
    def test_negative_cli_count_fails_at_parse_time(self):
        root = Path(__file__).resolve().parent
        completed = subprocess.run([
            sys.executable, str(root / "evaluate.py"), "--tta", "-1",
            "--checkpoint", str(root / "nonexistent-checkpoint.npz")
        ], capture_output=True, text=True, check=False, cwd=root)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--tta", completed.stderr)
        self.assertIn("nonnegative", completed.stderr)
        self.assertNotIn("no checkpoint", completed.stderr)

    def test_negative_view_count_never_evaluates_model(self):
        for views in (-1, -3):
            with self.subTest(views=views):
                model = LogitsModel()
                with self.assertRaisesRegex(ValueError, "nonnegative"):
                    tta_probs(model, np.array([[1.0, 2.0]]), None, None, views)
                self.assertEqual(model.calls, 0)

    def test_zero_is_clean_and_positive_is_mean_of_probabilities(self):
        x = np.array([[0.0, 0.0], [3.0, -1.0]])
        np.testing.assert_allclose(
            tta_probs(LogitsModel(), x, None, None, 0), predict_probs(LogitsModel(), x))
        warped = np.array([[3.0, -2.0], [-1.0, 1.0]])
        expected = (predict_probs(LogitsModel(), x)
                    + 2 * predict_probs(LogitsModel(), warped)) / 3
        got = tta_probs(LogitsModel(), x, lambda a, _: warped, None, 2, batch_size=1)
        np.testing.assert_allclose(got, expected)
        np.testing.assert_allclose(got.sum(axis=1), 1)


if __name__ == "__main__":
    unittest.main()
