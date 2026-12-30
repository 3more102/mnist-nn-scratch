"""Dense uses the last axis for features, regardless of sample rank."""
import unittest

import numpy as np
from nn.layers import Dense


class DenseSampleAxesTests(unittest.TestCase):
    def exercise(self, shape, bias=True):
        gen = np.random.default_rng(10)
        layer = Dense(3, 2, bias=bias, rng=gen, dtype=np.float64)
        x = gen.normal(size=shape)
        upstream = gen.normal(size=shape[:-1] + (2,))
        y = layer.forward(x)
        expected_y = np.empty(y.shape)
        expected_dw = np.zeros((3, 2))
        expected_db = np.zeros(2)
        expected_dx = np.empty(x.shape)
        for prefix in np.ndindex(shape[:-1]):
            row, grad = x[prefix], upstream[prefix]
            expected_y[prefix] = row @ layer.params["W"]
            if bias:
                expected_y[prefix] += layer.params["b"]
            expected_dw += np.outer(row, grad)
            expected_db += grad
            expected_dx[prefix] = layer.params["W"] @ grad
        np.testing.assert_allclose(y, expected_y)
        np.testing.assert_allclose(layer.backward(upstream), expected_dx)
        np.testing.assert_allclose(layer.grads["W"], expected_dw)
        if bias:
            np.testing.assert_allclose(layer.grads["b"], expected_db)

    def test_single_vector(self):
        self.exercise((3,))

    def test_two_sample_axes(self):
        self.exercise((2, 4, 3))

    def test_three_sample_axes_no_bias(self):
        self.exercise((2, 3, 4, 3), bias=False)

    def test_empty_sample_axis(self):
        self.exercise((2, 0, 3))

    def test_existing_matrix_use(self):
        self.exercise((5, 3))

    def test_shape_mismatch_preserves_gradients(self):
        layer = Dense(3, 2, dtype=np.float64)
        layer.forward(np.ones((2, 3, 3)))
        layer.grads["W"].fill(7)
        layer.grads["b"].fill(8)
        with self.assertRaisesRegex(ValueError, "gradient shape"):
            layer.backward(np.ones((6, 2)))
        np.testing.assert_array_equal(layer.grads["W"], np.full((3, 2), 7))
        np.testing.assert_array_equal(layer.grads["b"], np.full(2, 8))


if __name__ == "__main__":
    unittest.main()
