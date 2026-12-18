import tempfile
import unittest
from pathlib import Path

import numpy as np

import data


class LoadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "tiny.npz")
        self.train = np.arange(16, dtype=np.uint8).reshape(4, 2, 2)
        self.write(self.train)

    def write(self, train):
        np.savez(self.path, x_train=train, y_train=[0, 1, 0, 1],
                 x_test=np.full((1, 2, 2), 255, dtype=np.uint8), y_test=[1])

    def test_invalid_validation_split(self):
        for n in (-1, 4, 5, 1.5, True):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "val_size"):
                data.load(self.path, val_size=n)

    def test_uniform_training_pixels_are_rejected(self):
        self.write(np.full_like(self.train, 42))
        with self.assertRaisesRegex(ValueError, "positive.*standard deviation"):
            data.load(self.path, val_size=1)

    def test_valid_splits_keep_training_only_normalization(self):
        for n in (0, 1, 3):
            with self.subTest(n=n):
                sets = data.load(self.path, val_size=n, seed=0)
                order = np.random.default_rng(0).permutation(4)
                scaled = self.train[order[n:]].astype(np.float32) / 255
                self.assertEqual(sets["x_val"].shape, (n, 4))
                self.assertAlmostEqual(sets["mean"], float(scaled.mean()))
                self.assertAlmostEqual(sets["std"], float(scaled.std()))
                np.testing.assert_allclose(sets["x_test"], (1-scaled.mean())/scaled.std())


if __name__ == "__main__":
    unittest.main()
