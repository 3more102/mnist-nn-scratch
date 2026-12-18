"""Adam's scratch arithmetic should not overflow representable moments."""
import unittest

import numpy as np

from nn.optim import Adam


class AdamMomentTests(unittest.TestCase):
    def check_steps(self, dtype, gradients, betas):
        p = np.array([0.25, -0.25], dtype=dtype)
        g = np.zeros_like(p)
        opt = Adam([(p, g)], lr=0.05, betas=betas)
        expected = p.astype(np.float64)
        m = np.zeros_like(expected)
        v = np.zeros_like(expected)
        b1, b2 = betas
        for t, gradient in enumerate(gradients, 1):
            g[:] = [gradient, -gradient]
            d = g.astype(np.float64)
            m = b1 * m + (1 - b1) * d
            v = b2 * v + (1 - b2) * d ** 2
            expected -= 0.05 * (m / (1 - b1 ** t)) / (
                np.sqrt(v / (1 - b2 ** t)) + opt.eps
            )
            with np.errstate(over="raise", invalid="raise"):
                opt.step()
            np.testing.assert_allclose(opt.v[0], v, rtol=2e-6)
            np.testing.assert_allclose(p, expected, rtol=2e-6, atol=1e-7)
            np.testing.assert_array_equal(g, d)

    def test_float32_large_gradients_have_finite_weighted_moments(self):
        self.check_steps(np.float32, [1e20, -1.8e20, 0, 2e20], (0.9, 0.999))

    def test_normal_scale_and_zero_beta_control(self):
        for dtype in (np.float32, np.float64):
            for betas in ((0.9, 0.999), (0.9, 0.0)):
                with self.subTest(dtype=dtype, betas=betas):
                    self.check_steps(dtype, [1.0, -1.8, 0, 2.0], betas)
