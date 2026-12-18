"""Validate input arrays before splitting and reshaping the dataset."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from data import load


class DatasetGeometry(unittest.TestCase):
    def write(self, root, **replacements):
        arrays = dict(
            x_train=np.arange(24, dtype=np.uint8).reshape(4, 2, 3),
            y_train=np.array([0, 0, 1, 1]),
            x_test=np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
            y_test=np.array([0, 1]),
        )
        arrays.update(replacements)
        path = Path(root) / "fixture.npz"
        np.savez(path, **arrays)
        return str(path)

    def test_rejects_mismatched_counts_and_geometry(self):
        for update, expected in (
            ({"y_train": np.arange(5)}, "train image and label counts"),
            ({"y_test": np.arange(3)}, "test image and label counts"),
            ({"x_test": np.arange(12).reshape(2, 3, 2)}, "test image geometry"),
            ({"y_train": np.arange(4).reshape(4, 1)}, "train labels must be one-dimensional"),
        ):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(expected=expected):
                path = self.write(tmp, **update)
                with self.assertRaisesRegex(ValueError, expected):
                    load(path, val_size=1)

    def test_rectangular_images_keep_the_matching_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp)
            d = load(path, val_size=1, flatten=False)
        self.assertEqual(d["x_train"].shape, (3, 1, 2, 3))
        np.testing.assert_array_equal(d["y_test"], [0, 1])
        self.assertEqual(d["x_test"].shape, (2, 1, 2, 3))
