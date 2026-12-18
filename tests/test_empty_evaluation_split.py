import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nn.model import build_model, save_checkpoint


class EvaluationSplitTests(unittest.TestCase):
    def test_cli_explains_validation_split_missing_from_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.array([[[0, 90], [180, 255]], [[255, 180], [90, 0]]], dtype=np.uint8)
            labels = np.array([0, 1], dtype=np.uint8)
            cache = root / "data.npz"
            np.savez(cache, x_train=image, y_train=labels, x_test=image, y_test=labels)
            cfg = {"arch": "mlp", "input_dim": 4, "hidden": [2], "num_classes": 2}
            checkpoint = save_checkpoint(str(root / "model.npz"), build_model(cfg),
                                         cfg, {"val_size": 0, "seed": 0})
            # Use the genuine loader and CLI against a local deterministic cache.
            entry = ("import evaluate, sys; from functools import partial; "
                     "evaluate.data.load=partial(evaluate.data.load,path=sys.argv.pop(1)); "
                     "evaluate.main()")

            def invoke(split):
                return subprocess.run([sys.executable, "-c", entry, str(cache),
                                       "--checkpoint", checkpoint, "--split", split],
                                      capture_output=True, text=True)

            val = invoke("val")
            self.assertNotEqual(val.returncode, 0)
            self.assertIn("Validation split is empty", val.stderr)
            self.assertNotIn("Traceback", val.stderr)
            test = invoke("test")
            self.assertEqual(test.returncode, 0, test.stderr)
            self.assertIn("errors / 2", test.stdout)
