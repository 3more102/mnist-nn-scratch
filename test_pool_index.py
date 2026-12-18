import unittest

import numpy as np

from nn.conv import MaxPool2d


class PoolIndexTests(unittest.TestCase):
    def test_last_position_in_large_windows(self):
        for k in (16, 17, 24):
            with self.subTest(k=k):
                pool = MaxPool2d(k)
                x = np.zeros((1, 1, k, k), dtype=np.float32)
                x[0, 0, -1, -1] = 2
                y = pool.forward(x)
                dx = pool.backward(np.ones_like(y))
                self.assertEqual(y.item(), 2)
                self.assertEqual(dx[0, 0, -1, -1], 1)
                self.assertEqual(dx.sum(), 1)
