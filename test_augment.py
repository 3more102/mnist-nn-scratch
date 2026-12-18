import unittest
import numpy as np
from augment import ElasticDistort


class ElasticDistortTests(unittest.TestCase):
    def test_nonfinite_parameters(self):
        for alpha, sigma in ((np.nan, 6), (np.inf, 6), (1, np.inf)):
            with self.subTest(alpha=alpha, sigma=sigma), self.assertRaises(ValueError):
                ElasticDistort((1, 3, 4), alpha=alpha, sigma=sigma)

    def test_empty_flat_and_image_batches(self):
        warp = ElasticDistort((1, 3, 4))
        for shape in ((0, 12), (0, 1, 3, 4)):
            with self.subTest(shape=shape):
                x = np.empty(shape, dtype=np.float32)
                y = warp(x, np.random.default_rng(42))
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(y.dtype, x.dtype)

    def test_zero_displacement_identity(self):
        warp = ElasticDistort((1, 3, 4), alpha=0)
        x = np.arange(24, dtype=np.float32).reshape(2, 12)
        np.testing.assert_array_equal(warp(x, np.random.default_rng(42)), x)
