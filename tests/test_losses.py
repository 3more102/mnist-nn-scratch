import unittest

import numpy as np

from nn.losses import SoftmaxCrossEntropy


class SoftmaxCrossEntropyTests(unittest.TestCase):
    def setUp(self):
        self.logits = np.array([[0., 1., 2.], [2., 0., 1.]])

    def test_rejects_invalid_target_shapes_and_classes(self):
        for y in (np.array([1]), np.array([[1], [2]]), np.array([-1, 2]),
                  np.array([1, 3]), np.array([1., 2.])):
            with self.subTest(y=y), self.assertRaises(ValueError):
                SoftmaxCrossEntropy().forward(self.logits, y)

    def test_rejects_empty_batch(self):
        with self.assertRaises(ValueError):
            SoftmaxCrossEntropy().forward(self.logits[:0], np.array([], dtype=int))

    def test_backward_uses_forward_labels_even_if_buffer_is_reused(self):
        loss = SoftmaxCrossEntropy()
        y = np.array([0, 2], dtype=np.uint8)
        expected_probs = np.exp(self.logits)
        expected_probs /= expected_probs.sum(axis=1, keepdims=True)
        expected_loss = -np.log(expected_probs[[0, 1], [0, 2]]).mean()
        self.assertAlmostEqual(loss.forward(self.logits, y), expected_loss)
        expected_probs[[0, 1], [0, 2]] -= 1
        y[:] = [2, 0]
        np.testing.assert_allclose(loss.backward(), expected_probs / 2)
