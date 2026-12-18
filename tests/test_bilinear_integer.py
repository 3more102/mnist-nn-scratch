import unittest
import numpy as np
from augment import bilinear_sample


class BilinearInteger(unittest.TestCase):
    def test_integer_interpolation_does_not_wrap_before_weighting(self):
        coords = np.array([[0., .5, 1.]])
        cases = [(np.uint8, [250, 10], 130), (np.int8, [120, -120], 0),
                 (np.uint16, [65000, 100], 32550)]
        for dtype, pixels, middle in cases:
            with self.subTest(dtype=dtype):
                img = np.array(pixels, dtype=dtype).reshape(1, 1, 1, 2)
                actual = bilinear_sample(img, np.zeros_like(coords), coords, fill=0)
                self.assertEqual(actual.dtype, img.dtype)
                np.testing.assert_array_equal(actual, [[[pixels[0], middle, pixels[1]]]])

    def test_float_fill_and_fractional_output_unchanged(self):
        img = np.array([[[[10., 3.]]]], dtype=np.float32)
        xs = np.array([[-.5, .25, 1.5]])
        actual = bilinear_sample(img, np.zeros_like(xs), xs, fill=2)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, [[[6., 8.25, 2.5]]])
