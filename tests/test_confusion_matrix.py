import unittest
import numpy as np
from evaluate import confusion_matrix


class ConfusionMatrixTests(unittest.TestCase):
    def test_malformed_labels_cannot_silently_add_observations(self):
        for truth, prediction in (([-1], [0]), ([0], [-1]), ([0, 1], [0]),
                                  ([[0], [1]], [0, 1]), ([2], [0]), ([0], [2]),
                                  ([0.5], [0])):
            with self.subTest(truth=truth, prediction=prediction), self.assertRaises(ValueError):
                confusion_matrix(np.array(truth), np.array(prediction), 2)

    def test_valid_counts_and_empty_integer_inputs(self):
        np.testing.assert_array_equal(confusion_matrix(np.array([0, 1, 1, 1]),
                                                       np.array([1, 0, 0, 1]), 2),
                                      [[0, 1], [2, 1]])
        empty = np.array([], dtype=int)
        np.testing.assert_array_equal(confusion_matrix(empty, empty, 2), np.zeros((2, 2)))
