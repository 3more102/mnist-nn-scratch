import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from nn import model


class AtomicCheckpointTests(unittest.TestCase):
    def test_failure_keeps_last_good_checkpoint(self):
        config = {"arch": "mlp", "input_dim": 2, "hidden": [2], "num_classes": 2}
        network = model.build_model(config, rng=np.random.default_rng(5))
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "weights.npz"
            model.save_checkpoint(str(target), network, config, {"epoch": 1})
            previous = target.read_bytes()

            def interrupted(destination, **_payload):
                if hasattr(destination, "write"):
                    destination.write(b"partial zip")
                else:
                    Path(destination).write_bytes(b"partial zip")
                raise OSError("simulated checkpoint write failure")

            with patch.object(model.np, "savez", side_effect=interrupted):
                with self.assertRaisesRegex(OSError, "simulated checkpoint"):
                    model.save_checkpoint(str(target), network, config, {"epoch": 2})
            self.assertEqual(target.read_bytes(), previous)
            self.assertEqual(list(Path(tmp).iterdir()), [target])
            self.assertEqual(model.load_checkpoint(str(target))[2], {"epoch": 1})
            self.assertEqual(model.save_checkpoint(str(target), network, config, {"epoch": 3}), str(target))
            self.assertEqual(model.load_checkpoint(str(target))[2], {"epoch": 3})
