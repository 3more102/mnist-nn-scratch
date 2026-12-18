"""Small half-precision inputs against a double-precision numeric oracle."""
import unittest
import numpy as np
from nn.losses import SoftmaxCrossEntropy


class HalfPrecisionLoss(unittest.TestCase):
    def test_large_half_precision_gaps_stay_finite(self):
        for values, labels in (([[60000, -60000]], [1]), ([[50000, -50000], [-50000, 50000]], [1, 0])):
            with self.subTest(values=values), np.errstate(over="ignore"):
                x = np.array(values, dtype=np.float16)
                y = np.array(labels)
                reference = SoftmaxCrossEntropy()
                actual = SoftmaxCrossEntropy()
                expected_loss = reference.forward(x.astype(np.float64), y)
                self.assertAlmostEqual(float(actual.forward(x, y)), expected_loss)
                np.testing.assert_allclose(actual.backward(), reference.backward(), atol=1e-7)

    def test_ordinary_half_precision_and_float64_agree(self):
        x = np.array([[0.25, -1.75, 1.5], [0, -0.5, 2.25]], dtype=np.float16)
        y = np.array([2, 0])
        expected = SoftmaxCrossEntropy()
        actual = SoftmaxCrossEntropy()
        self.assertAlmostEqual(float(actual.forward(x, y)), expected.forward(x.astype(np.float64), y), places=6)
        np.testing.assert_allclose(actual.backward(), expected.backward(), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
