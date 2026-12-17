"""Offline checkpoint round-trip and precision regressions."""

import io
import unittest
from unittest.mock import patch

import numpy as np

from nn.model import build_model, load_checkpoint, save_checkpoint


class CheckpointTests(unittest.TestCase):
    def roundtrip(self, dtype, config):
        model = build_model(config, rng=np.random.default_rng(19), dtype=dtype)
        model.layers[-1].params["W"].fill(0)
        model.layers[-1].params["b"][:] = [1, 1 + np.finfo(dtype).eps]
        x = np.zeros((3, config["input_dim"]), dtype=dtype)
        extra = {"epoch": 2}
        stream = io.BytesIO()
        write_npz = np.savez
        with patch("nn.model.np.savez",
                   side_effect=lambda _, **payload: write_npz(stream, **payload)):
            self.assertEqual(save_checkpoint("checkpoint", model, config, extra), "checkpoint.npz")
        stream.seek(0)
        restored, got_config, got_extra = load_checkpoint(stream)
        self.assertEqual(got_config, config)
        self.assertEqual(got_extra, extra)
        expected_state = model.state_dict()
        restored_state = restored.state_dict()
        self.assertEqual(expected_state.keys(), restored_state.keys())
        for key in expected_state:
            self.assertEqual(restored_state[key].dtype, expected_state[key].dtype, key)
            np.testing.assert_array_equal(restored_state[key], expected_state[key])
        np.testing.assert_array_equal(restored.predict(x), np.ones(3, dtype=np.int64))
        np.testing.assert_array_equal(restored.predict(x), model.predict(x))

    def test_float64_keeps_small_class_margin(self):
        self.roundtrip(np.float64, {"input_dim": 2, "hidden": [], "num_classes": 2})

    def test_float32_with_batchnorm_remains_compatible(self):
        self.roundtrip(np.float32, {
            "arch": "mlp", "input_dim": 2, "hidden": [3], "num_classes": 2, "batchnorm": True,
        })


if __name__ == "__main__":
    unittest.main()
