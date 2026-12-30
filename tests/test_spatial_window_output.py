"""Do not silently train on empty convolution/pooling feature maps."""
import numpy as np
import pytest

from nn.conv import Conv2d, MaxPool2d, out_size
from nn.model import build_cnn


@pytest.mark.parametrize('size,kernel,stride,padding', [(2,3,1,0),(1,2,2,0),(2,5,1,1),(1,4,2,1)])
def test_no_window_is_rejected(size, kernel, stride, padding):
    with pytest.raises(ValueError, match='spatial'):
        out_size(size, kernel, stride, padding)


@pytest.mark.parametrize('height,width', [(2,2),(2,4),(4,2)])
@pytest.mark.parametrize('kind', ['conv','pool'])
def test_forward_rejects_empty_spatial_map(height, width, kind):
    layer = Conv2d(1, 2, 3) if kind == 'conv' else MaxPool2d(3)
    with pytest.raises(ValueError, match='spatial'):
        layer.forward(np.ones((1,1,height,width), dtype=np.float32))


def test_cnn_construction_rejects_empty_feature_map():
    config = {'input_shape': [1,1,1], 'channels': [2], 'kernel_size': 1,
              'num_classes': 3, 'fc_hidden': []}
    with pytest.raises(ValueError, match='spatial'):
        build_cnn(config, rng=np.random.default_rng(4))


def test_valid_windows_at_boundary_have_original_values():
    x = np.arange(9, dtype=np.float64).reshape(1,1,3,3)
    conv = Conv2d(1,1,3,bias=False,dtype=np.float64)
    conv.params['W'][...] = 1
    y = conv.forward(x)
    np.testing.assert_array_equal(y, [[[[36.]]]])
    np.testing.assert_array_equal(conv.backward(np.ones_like(y)), np.ones_like(x))
    pool = MaxPool2d(3)
    y = pool.forward(x)
    np.testing.assert_array_equal(y, [[[[8.]]]])
    expected = np.zeros_like(x)
    expected[0,0,2,2] = 1.
    np.testing.assert_array_equal(pool.backward(np.ones_like(y)), expected)


def test_padding_can_make_a_larger_window_valid():
    assert out_size(1,3,1,1) == 1
    conv = Conv2d(1,1,3,padding=1,bias=False,dtype=np.float64)
    conv.params['W'][...] = 1
    np.testing.assert_array_equal(conv.forward(np.array([[[[5.]]]])), [[[[5.]]]])
