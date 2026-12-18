"""Check the scheduler budget against real training updates on a tiny split."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import train


class TrainSteps(unittest.TestCase):
    def run_training(self, out, batch_size, batchnorm):
        x = np.arange(20, dtype=np.float32).reshape(5, 4) / 20
        y = np.array([0, 1, 0, 1, 0])
        data = dict(x_train=x, y_train=y, x_val=x[:2], y_val=y[:2],
                    x_test=x[-2:], y_test=y[-2:], num_classes=2, input_dim=4,
                    image_shape=(2, 2), mean=0.0, std=1.0, fill=0.0)
        original = train.CosineSchedule
        totals, observed = [], []

        class TracedSchedule(original):
            def __init__(self, base_lr, total_steps, **options):
                totals.append(total_steps)
                super().__init__(base_lr, total_steps, **options)

            def __call__(self, step):
                observed.append(step)
                return super().__call__(step)

        argv = ["train.py", "--epochs", "2", "--batch-size", str(batch_size),
                "--hidden", "3", "--out", str(out)]
        if not batchnorm:
            argv.append("--no-batchnorm")
        with (patch.object(sys, "argv", argv),
              patch.object(train.data, "load", return_value=data),
              patch.object(train, "CosineSchedule", TracedSchedule),
              contextlib.redirect_stdout(io.StringIO())):
            train.main()
        return totals, observed

    def test_skipped_singletons_do_not_consume_schedule_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "model.npz"
            for batchnorm, count in ((True, 4), (False, 6)):
                with self.subTest(batchnorm=batchnorm):
                    totals, observed = self.run_training(out, 2, batchnorm)
                    self.assertEqual(totals, [count])
                    self.assertEqual(observed, list(range(count)))
                    self.assertTrue(out.is_file())

    def test_batch_size_one_with_batchnorm_exits_without_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "model.npz"
            with self.assertRaisesRegex(SystemExit, "No training batches"):
                self.run_training(out, 1, True)
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
