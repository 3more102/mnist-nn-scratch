import unittest
import numpy as np
from nn.optim import Adam


class AdamConfiguration(unittest.TestCase):
    def test_invalid_coefficients_rejected_before_updating(self):
        for kwargs in ({"betas": (1, 0.9)}, {"betas": (0.9, 1)},
                       {"betas": (-0.1, 0.9)}, {"betas": (0.9, float("nan"))},
                       {"eps": 0}, {"eps": float("inf")}, {"eps": -1e-8}):
            p = np.array([1.0])
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Adam([(p, np.zeros_like(p))], **kwargs)
                np.testing.assert_array_equal(p, [1.0])

    def test_zero_beta_and_zero_gradient_are_valid(self):
        p = np.array([1.0])
        g = np.array([0.0])
        opt = Adam([(p, g)], betas=(0, 0), lr=.1)
        with np.errstate(all="raise"):
            opt.step()
            np.testing.assert_array_equal(p, [1.0])
            g[0] = 2
            opt.step()
        np.testing.assert_allclose(p, [0.9])
