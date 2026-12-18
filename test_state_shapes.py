"""Regression tests for restoring Sequential weights and running statistics."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nn import build_model, load_checkpoint, save_checkpoint


CONFIG = {"input_dim": 3, "hidden": [4], "num_classes": 2, "batchnorm": True}


class StateShapes(unittest.TestCase):
    def setUp(self):
        self.model = build_model(CONFIG, rng=np.random.default_rng(22))
        self.original = self.model.state_dict()

    def assert_unchanged(self):
        for key, value in self.model.state_dict().items():
            np.testing.assert_array_equal(value, self.original[key])

    def test_broadcastable_checkpoint_weight_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "source.npz"
            edited = Path(work) / "edited.npz"
            save_checkpoint(str(source), self.model, CONFIG)
            with np.load(source, allow_pickle=False) as checkpoint:
                entries = {key: checkpoint[key] for key in checkpoint.files}
            entries["0.p.W"] = entries["0.p.W"][:1]
            np.savez(edited, **entries)
            with self.assertRaisesRegex(ValueError, r"0\.p\.W.*shape"):
                load_checkpoint(edited)

    def test_bad_late_buffer_keeps_previous_state(self):
        candidate = {key: np.ones_like(value) for key, value in self.original.items()}
        candidate["1.b.running_var"] = np.ones(7, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, r"1\.b\.running_var.*shape"):
            self.model.load_state_dict(candidate)
        self.assert_unchanged()

    def test_missing_late_parameter_keeps_previous_state(self):
        candidate = {key: np.ones_like(value) for key, value in self.original.items()}
        candidate.pop(next(reversed(candidate)))
        with self.assertRaises(KeyError):
            self.model.load_state_dict(candidate)
        self.assert_unchanged()

    def test_valid_state_updates_arrays_in_place(self):
        parameters = [p for p, _ in self.model.parameters()]
        candidate = {key: value + 1 for key, value in self.original.items()}
        self.model.load_state_dict(candidate)
        for previous, (current, _) in zip(parameters, self.model.parameters()):
            self.assertIs(previous, current)
        for key, value in self.model.state_dict().items():
            np.testing.assert_array_equal(value, candidate[key])


if __name__ == "__main__":
    unittest.main()
