"""Validation and zero-strength controls for RandomAffine."""

import unittest

import numpy as np

from augment import RandomAffine


class RandomAffineRanges(unittest.TestCase):
    def test_invalid_strengths_fail_before_sampling(self):
        for option, value in (
            ("rotation", -1.0), ("rotation", float("nan")),
            ("translate", -1.0), ("translate", float("inf")),
            ("scale", -0.1), ("scale", float("nan")),
            ("scale", 1.0), ("scale", 1.1),
        ):
            with self.subTest(option=option, value=value):
                with self.assertRaisesRegex(ValueError, option):
                    RandomAffine((1, 2, 3), **{option: value})

    def test_zero_strength_is_identity_for_both_layouts(self):
        warp = RandomAffine((1, 2, 3), rotation=0, translate=0, scale=0)
        seed = np.random.default_rng(1)
        images = np.arange(12, dtype=np.float32).reshape(2, 1, 2, 3)
        for x in (images, images.reshape(2, 6)):
            np.testing.assert_array_equal(warp(x, seed), x)

    def test_scale_below_one_produces_finite_same_shape_output(self):
        warp = RandomAffine((1, 2, 3), scale=0.99)
        x = np.arange(12, dtype=np.float32).reshape(2, 6)
        y = warp(x, np.random.default_rng(2))
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.isfinite(y).all())


if __name__ == "__main__":
    unittest.main()
