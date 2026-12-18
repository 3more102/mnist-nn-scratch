"""Exercise real small training runs and validate their persisted JSON."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import data
import train


def strict_load(s):
    def reject(token):
        raise ValueError(f"non-JSON constant {token}")
    return json.loads(s, parse_constant=reject)


class TrainingHistoryJSON(unittest.TestCase):
    def check_run(self, val_size):
        with tempfile.TemporaryDirectory() as local:
            root = Path(local)
            dataset = root / "tiny.npz"
            out = root / "tiny-model.npz"
            np.savez(dataset,
                     x_train=np.arange(8 * 4, dtype=np.uint8).reshape(8, 2, 2),
                     y_train=np.tile([0, 1], 4),
                     x_test=np.arange(2 * 4, dtype=np.uint8).reshape(2, 2, 2),
                     y_test=[0, 1])
            args = ["train.py", "--epochs", "1", "--hidden", "3", "--batch-size", "3",
                    "--val-size", str(val_size), "--dropout", "0", "--no-batchnorm",
                    "--out", str(out)]
            actual_load = data.load
            with patch.object(sys, "argv", args), \
                 patch.object(data, "load", side_effect=lambda **kw: actual_load(str(dataset), **kw)), \
                 contextlib.redirect_stdout(io.StringIO()):
                train.main()
            with np.load(out, allow_pickle=False) as record:
                metadata = strict_load(str(record["__extra__"]))
            history = strict_load((root / "tiny-model_history.json").read_text())
            if val_size:
                self.assertIsInstance(metadata["val_acc"], float)
                self.assertEqual(history["history"]["val_acc"], [metadata["val_acc"]])
            else:
                self.assertNotIn("val_acc", metadata)
                self.assertEqual(history["history"]["val_acc"], [None])
                self.assertEqual(history["best_epoch"], 1)

    def test_without_validation_writes_strict_json(self):
        self.check_run(0)

    def test_with_validation_keeps_numeric_accuracy(self):
        self.check_run(2)


if __name__ == "__main__":
    unittest.main()
