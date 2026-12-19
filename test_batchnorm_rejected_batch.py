"""A rejected singleton must not alter prior valid BatchNorm gradients."""
import numpy as np
import pytest

from nn.conv import BatchNorm2d
from nn.layers import BatchNorm1d


@pytest.mark.parametrize("layer_type, shape, rejected_shape", [
    (BatchNorm1d, (4, 2), (1, 2)),
    (BatchNorm2d, (2, 2, 2, 2), (1, 2, 1, 1)),
])
def test_rejected_singleton_preserves_valid_training_gradient(layer_type, shape, rejected_shape):
    layer = layer_type(2, dtype=np.float64)
    x = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    dout = np.cos(x)
    axes = (0,) + tuple(range(2, len(shape)))
    centered = x - x.mean(axis=axes, keepdims=True)
    std = np.sqrt(np.mean(centered**2, axis=axes, keepdims=True) + layer.eps)
    norm = centered / std
    expected = (dout - dout.mean(axis=axes, keepdims=True)
                - norm * (dout * norm).mean(axis=axes, keepdims=True)) / std

    np.testing.assert_allclose(layer.forward(x), norm)
    buffers = {key: value.copy() for key, value in layer.buffers.items()}
    with pytest.raises(ValueError, match="at least 2 samples"):
        layer.forward(np.zeros(rejected_shape, dtype=x.dtype))
    for key, value in buffers.items():
        np.testing.assert_array_equal(layer.buffers[key], value)
    np.testing.assert_allclose(layer.backward(dout), expected, atol=1e-12)
    np.testing.assert_allclose(layer.grads["gamma"], (dout * norm).sum(axis=axes))
    np.testing.assert_allclose(layer.grads["beta"], dout.sum(axis=axes))


def test_rejected_singleton_does_not_make_eval_cache_usable():
    layer = BatchNorm1d(2)
    x = np.ones((1, 2), dtype=np.float32)
    layer.forward(x, training=False)
    with pytest.raises(ValueError, match="at least 2 samples"):
        layer.forward(x)
    with pytest.raises(RuntimeError, match="eval-mode"):
        layer.backward(x)
