import unittest

import numpy as np

from nn import BatchNorm1d, BatchNorm2d


class BatchNormFeatureAxis(unittest.TestCase):
    def test_wrong_feature_axis_never_broadcasts_into_running_state(self):
        for cls, wrong, correct in ((BatchNorm1d, (3, 1), (3, 2)),
                                    (BatchNorm2d, (2, 1, 2, 2), (2, 2, 2, 2))):
            for training in (False, True):
                with self.subTest(layer=cls.__name__, training=training):
                    layer = cls(2)
                    with self.assertRaisesRegex(ValueError, "feature axis"):
                        layer.forward(np.ones(wrong), training=training)
                    np.testing.assert_array_equal(layer.buffers["running_mean"], [0, 0])
                    np.testing.assert_array_equal(layer.buffers["running_var"], [1, 1])
                    self.assertEqual(layer.forward(np.ones(correct), training=training).shape, correct)

    def test_missing_feature_axis_reports_clear_error(self):
        with self.assertRaisesRegex(ValueError, "feature axis"):
            BatchNorm1d(2).forward(np.array([1., 2.]))
