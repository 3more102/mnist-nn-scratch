"""Error reports render the dataset geometry rather than a hard-coded square."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluate import save_error_grid

try:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.axes import Axes
except ImportError:
    plt = None


@unittest.skipIf(plt is None, "matplotlib is optional")
class ErrorGridGeometry(unittest.TestCase):
    def test_rectangular_errors_plot_in_flat_and_channel_first_layouts(self):
        image = np.arange(6, dtype=np.float32).reshape(2, 3) / 5
        seen = []
        original = Axes.imshow

        def track(axes, data, *args, **kwargs):
            seen.append(np.array(data))
            return original(axes, data, *args, **kwargs)

        for shape in ((1, 6), (1, 1, 2, 3)):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as tmp:
                png = Path(tmp) / "mistakes.png"
                open_before = list(plt.get_fignums())
                with patch.object(Axes, "imshow", new=track):
                    save_error_grid(png, image.reshape(shape), np.array([0]), np.array([1]), np.array([0.75]),
                                    0.0, 1.0, image_shape=(1, 2, 3))
                np.testing.assert_array_equal(seen[-1], image)
                self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(plt.get_fignums(), open_before)
