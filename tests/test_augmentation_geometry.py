"""Reject silently reinterpreted image layouts at the augmentation boundary."""
import numpy as np
import pytest

from augment import ElasticDistort, RandomAffine


@pytest.mark.parametrize("factory", [RandomAffine, ElasticDistort])
@pytest.mark.parametrize("shape", [(2, 2, 5, 3), (2, 3, 5, 2), (2, 2, 15), (2, 1, 30)])
def test_reject_wrong_layout_without_consuming_rng(factory, shape):
    warp = factory((2, 3, 5))
    rng = np.random.default_rng(123)
    control = np.random.default_rng(123)

    with pytest.raises(ValueError, match="geometry"):
        warp(np.arange(np.prod(shape), dtype=np.float32).reshape(shape), rng)

    np.testing.assert_array_equal(rng.random(8), control.random(8))


@pytest.mark.parametrize("factory", [RandomAffine, ElasticDistort])
def test_flat_and_nchw_layouts_produce_same_warp(factory):
    x = np.arange(60, dtype=np.float32).reshape(2, 2, 3, 5)
    warp = factory((2, 3, 5))
    flat = warp(x.reshape(2, 30), np.random.default_rng(42))
    nchw = warp(x, np.random.default_rng(42))

    assert flat.shape == (2, 30)
    assert nchw.shape == x.shape
    np.testing.assert_array_equal(flat, nchw.reshape(2, 30))
