import unittest

import numpy as np

from nn.model import Sequential


class PredictBatchTests(unittest.TestCase):
    def test_invalid_batch_size_rejected_even_on_empty_input(self):
        for n in (0, 3):
            for batch_size in (0, -1, -5):
                with self.subTest(n=n, batch_size=batch_size):
                    with self.assertRaisesRegex(ValueError, "batch_size must be positive"):
                        Sequential().predict(np.ones((n, 2)), batch_size=batch_size)

    def test_partial_batch_and_empty_input(self):
        logits = np.array([[1., 3.], [4., 2.], [2., 3.]])
        np.testing.assert_array_equal(Sequential().predict(logits, batch_size=2), [1, 0, 1])
        empty = Sequential().predict(logits[:0], batch_size=2)
        self.assertEqual(empty.shape, (0,))
        self.assertEqual(empty.dtype, np.int64)
