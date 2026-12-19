"""Rectangular max pool with explicit square stride, checked by loops."""
import numpy as np
import pytest

from nn.conv import MaxPool2d


@pytest.mark.parametrize("kernel, stride", [
    ((2, 3), 2), ((2, 3), (2, 2)), ((3, 2), 3), ((2, 3), 1),
])
def test_explicit_square_stride_uses_both_output_axes(kernel, stride):
    # Every pair of horizontally adjacent positions ties. The dominant pair
    # straddles neighbouring windows, exercising gradient accumulation.
    arr = np.array([[0, 0, 4, 4, 1, 1, 2], [0, 0, 4, 4, 1, 1, 2],
                    [1, 1, 5, 5, 0, 0, 3], [1, 1, 5, 5, 0, 0, 3],
                    [2, 2, 6, 6, 1, 1, 4], [2, 2, 6, 6, 1, 1, 4]])
    x = np.stack((arr, arr + 50, arr + 100, arr + 150)).reshape(2, 2, 6, 7)
    x = x.astype(np.float64)
    st = stride if isinstance(stride, int) else stride[0]
    kh, kw = kernel
    starts = (range(0, x.shape[-2] - kh + 1, st), range(0, x.shape[-1] - kw + 1, st))
    expected = np.zeros((2, 2, len(starts[0]), len(starts[1])))
    weights = np.arange(1, expected.size + 1).reshape(expected.shape).astype(float)
    gradient = np.zeros_like(x)
    for n, c in np.ndindex(x.shape[:2]):
        for row, y in enumerate(starts[0]):
            for col, x0 in enumerate(starts[1]):
                coords = [(y + dy, x0 + dx) for dy in range(kh) for dx in range(kw)]
                iy, ix = max(coords, key=lambda p: x[n, c, p[0], p[1]])
                expected[n, c, row, col] = x[n, c, iy, ix]
                gradient[n, c, iy, ix] += weights[n, c, row, col]

    pool = MaxPool2d(kernel, stride=stride)
    np.testing.assert_array_equal(pool.forward(x), expected)
    np.testing.assert_array_equal(pool.backward(weights), gradient)


@pytest.mark.parametrize("stride", [None, (2, 3)])
def test_unsupported_asymmetric_stride_is_still_rejected(stride):
    with pytest.raises(ValueError, match="stride must be square"):
        MaxPool2d((2, 3), stride=stride)
