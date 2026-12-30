"""Batch normalization hyperparameters must keep running statistics valid."""
import numpy as np
import pytest

from nn import BatchNorm1d, BatchNorm2d


@pytest.mark.parametrize('layer', [BatchNorm1d, BatchNorm2d])
@pytest.mark.parametrize('momentum', [-0.1, 1.1, np.inf, -np.inf, np.nan])
def test_invalid_momentum(layer, momentum):
    with pytest.raises(ValueError, match='momentum'):
        layer(2, momentum=momentum)


@pytest.mark.parametrize('layer', [BatchNorm1d, BatchNorm2d])
@pytest.mark.parametrize('eps', [0.0, -1e-5, np.inf, -np.inf, np.nan])
def test_invalid_epsilon(layer, eps):
    with pytest.raises(ValueError, match='eps'):
        layer(2, eps=eps)


@pytest.mark.parametrize('layer,shape', [(BatchNorm1d,(4,2)),(BatchNorm2d,(2,2,2,2))])
@pytest.mark.parametrize('momentum', [0.0,0.75,1.0])
def test_valid_running_statistics(layer, shape, momentum):
    x=np.arange(np.prod(shape),dtype=np.float64).reshape(shape)
    axes=(0,)+tuple(range(2,x.ndim))
    bshape=(1,2)+(1,)*(x.ndim-2)
    bn=layer(2,momentum=momentum,eps=0.25,dtype=np.float64)
    mean=x.mean(axis=axes)
    var=x.var(axis=axes)
    expected=(x-mean.reshape(bshape))/np.sqrt(var.reshape(bshape)+0.25)
    np.testing.assert_allclose(bn.forward(x),expected)
    np.testing.assert_allclose(bn.buffers['running_mean'],(1-momentum)*mean)
    np.testing.assert_allclose(bn.buffers['running_var'],momentum+(1-momentum)*var)
    frozen_mean=bn.buffers['running_mean'].reshape(bshape)
    frozen_var=bn.buffers['running_var'].reshape(bshape)
    np.testing.assert_allclose(bn.forward(x,training=False),(x-frozen_mean)/np.sqrt(frozen_var+0.25))
