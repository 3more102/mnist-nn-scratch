"""Convolutional layers, built on im2col.

Images are NCHW: (batch, channels, height, width).

A convolution written as a Python loop over output pixels is unusably slow in
NumPy.  The standard fix is im2col: copy every sliding window into a row of a
big matrix, and the whole convolution becomes one matmul that BLAS runs at
full speed.  It trades memory for time, and for MNIST-sized tensors that is a
trade worth making by a wide margin.
"""

import numpy as np

from .layers import BatchNorm1d, Layer


def _pair(v):
    """Accept 3 or (3, 3) for a kernel argument."""
    return (v, v) if isinstance(v, int) else tuple(v)


def _scalar_stride(stride, kh, kw, where):
    """Collapse a stride to the single scalar `im2col` can actually apply.

    `im2col` carries one stride for both axes, so an asymmetric window is not
    representable.  Getting that wrong is invisible — striding the width axis
    by the *kernel height* just skips columns and silently drops input — so
    the unsupported cases raise here instead of quietly returning a smaller
    feature map.
    """
    sh, sw = _pair(stride)
    if sh != sw:
        raise ValueError(f"{where}: stride must be square, got {(sh, sw)}")
    if kh != kw and sh == kh:
        raise ValueError(
            f"{where}: a non-square {kh}x{kw} kernel needs an explicit square "
            f"stride; the default would stride both axes by {kh} and skip "
            f"input along the width")
    return sh


def out_size(size, kernel, stride, pad):
    return (size + 2 * pad - kernel) // stride + 1


def im2col(x, kh, kw, stride, pad):
    """Sliding (kh, kw) windows as a matrix of shape (N*OH*OW, C*kh*kw).

    The extraction is a stride trick rather than a loop: `as_strided`
    reinterprets the padded buffer with a 6-D shape whose last two axes step by
    `stride`.  Nothing is copied until the final reshape, which has to
    materialise the result because the transposed view is not contiguous.
    """
    n, c, h, w = x.shape
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    x = np.ascontiguousarray(x)          # as_strided demands a known layout

    oh = out_size(h, kh, stride, pad)
    ow = out_size(w, kw, stride, pad)
    sn, sc, sh, sw = x.strides

    # Read-only: the windows overlap in memory, so writing through this view
    # would corrupt neighbouring patches.
    patches = np.lib.stride_tricks.as_strided(
        x,
        shape=(n, c, kh, kw, oh, ow),
        strides=(sn, sc, sh, sw, sh * stride, sw * stride),
        writeable=False,
    )
    cols = patches.transpose(0, 4, 5, 1, 2, 3).reshape(n * oh * ow, c * kh * kw)
    return cols, oh, ow


def col2im(cols, x_shape, kh, kw, stride, pad):
    """Scatter patch gradients back onto image positions.

    Every input pixel feeds several output pixels whenever the windows overlap,
    so its gradient is a *sum* over those windows.  Hence the loop over the
    kernel (25 iterations for 5x5) with `+=` rather than a single assignment —
    each iteration is one vectorised strided add.
    """
    n, c, h, w = x_shape
    oh = out_size(h, kh, stride, pad)
    ow = out_size(w, kw, stride, pad)

    # Materialise the transpose once.  Left as a view, each `cols[:, :, i, j]`
    # below is a strided gather with the spatial axes scattered kh*kw apart in
    # memory; making it contiguous first pays one copy and turns the 25 adds
    # into cache-friendly runs.  Measured ~1.8x on the 16->32 layer.
    cols = np.ascontiguousarray(
        cols.reshape(n, oh, ow, c, kh, kw).transpose(0, 3, 4, 5, 1, 2))
    dx = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=cols.dtype)
    for i in range(kh):
        for j in range(kw):
            dx[:, :, i:i + oh * stride:stride, j:j + ow * stride:stride] += \
                cols[:, :, i, j]

    return dx[:, :, pad:pad + h, pad:pad + w] if pad else dx


class Conv2d(Layer):
    """2-D cross-correlation (what everyone calls convolution in deep learning).

    Weights are (out_channels, in_channels, kh, kw).  Flattened to
    (out_channels, in_channels*kh*kw) they multiply the im2col matrix directly.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, bias=True, init="he", rng=None, dtype=np.float32):
        super().__init__()
        rng = np.random.default_rng() if rng is None else rng
        kh, kw = _pair(kernel_size)

        # Fan-in counts every input that touches one output: the whole window
        # across every input channel; fan-out is the same window seen from the
        # other side.
        fan_in = in_channels * kh * kw
        fan_out = out_channels * kh * kw
        if init == "he":
            std = np.sqrt(2.0 / fan_in)
        elif init == "lecun":
            std = np.sqrt(1.0 / fan_in)
        elif init == "xavier":
            std = np.sqrt(2.0 / (fan_in + fan_out))
        else:
            # Dense raises on an unknown name; falling through to a default
            # here instead would let a config typo silently rescale every
            # filter in the network, which nothing downstream would flag.
            raise ValueError(f"unknown init {init!r}")

        W = rng.normal(0.0, std,
                       size=(out_channels, in_channels, kh, kw)).astype(dtype)
        self.params = {"W": W}
        self.grads = {"W": np.zeros_like(W)}

        # Same story as Dense: a bias in front of BatchNorm2d cancels exactly.
        self.bias = bias
        if bias:
            b = np.zeros(out_channels, dtype=dtype)
            self.params["b"] = b
            self.grads["b"] = np.zeros_like(b)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kh, kw
        self.stride = stride
        self.padding = padding

    def forward(self, x, training=True):
        self.x_shape = x.shape
        cols, oh, ow = im2col(x, self.kh, self.kw, self.stride, self.padding)
        self.cols = cols

        w_flat = self.params["W"].reshape(self.out_channels, -1)
        out = cols @ w_flat.T                       # (N*OH*OW, out_channels)
        if self.bias:
            out += self.params["b"]

        n = x.shape[0]
        return out.reshape(n, oh, ow, self.out_channels).transpose(0, 3, 1, 2)

    def backward(self, dout):
        oc = self.out_channels
        d = dout.transpose(0, 2, 3, 1).reshape(-1, oc)   # (N*OH*OW, out_channels)

        # Written `cols.T @ d` rather than the more natural `d.T @ cols`.
        # Same matrix, but NumPy is ~300x slower on the second form here: its
        # left operand has only out_channels rows (32) against a reduction over
        # N*OH*OW (~25k), and that shape hits a pathological path.  The two
        # agree to float32 summation-order noise; measured, not assumed.
        self.grads["W"][...] = (self.cols.T @ d).T.reshape(self.params["W"].shape)
        if self.bias:
            self.grads["b"][...] = d.sum(axis=0)

        dcols = d @ self.params["W"].reshape(oc, -1)
        return col2im(dcols, self.x_shape, self.kh, self.kw, self.stride,
                      self.padding)

    def __repr__(self):
        extra = "" if self.bias else ", bias=False"
        return (f"Conv2d({self.in_channels}, {self.out_channels}, "
                f"kernel={self.kh}x{self.kw}, stride={self.stride}, "
                f"pad={self.padding}{extra})")


class MaxPool2d(Layer):
    """Max over each (kernel x kernel) window, per channel.

    No padding option on purpose: im2col pads with zeros, and zero is not a
    neutral element for max — on an all-negative feature map the padding would
    win and the layer would quietly output 0 at the borders.
    """

    def __init__(self, kernel_size=2, stride=None):
        super().__init__()
        self.kh, self.kw = _pair(kernel_size)
        self.stride = _scalar_stride(
            (self.kh, self.kw) if stride is None else stride,
            self.kh, self.kw, "MaxPool2d")

    def forward(self, x, training=True):
        n, c, h, w = x.shape
        self.x_shape = x.shape

        # Pool each channel independently by folding channels into the batch.
        cols, oh, ow = im2col(x.reshape(n * c, 1, h, w),
                              self.kh, self.kw, self.stride, 0)
        self.argmax = cols.argmax(axis=1)

        out = cols[np.arange(cols.shape[0]), self.argmax]
        return out.reshape(n, c, oh, ow)

    def backward(self, dout):
        n, c, h, w = self.x_shape

        # Only the winning element of each window gets gradient; the rest had
        # no influence on the output at all.
        d = dout.reshape(-1)
        dcols = np.zeros((d.shape[0], self.kh * self.kw), dtype=dout.dtype)
        dcols[np.arange(d.shape[0]), self.argmax] = d

        dx = col2im(dcols, (n * c, 1, h, w), self.kh, self.kw, self.stride, 0)
        return dx.reshape(n, c, h, w)

    def __repr__(self):
        return f"MaxPool2d(kernel={self.kh}x{self.kw}, stride={self.stride})"


class Flatten(Layer):
    """(N, C, H, W) -> (N, C*H*W), the bridge from conv stack to Dense head."""

    def forward(self, x, training=True):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class BatchNorm2d(BatchNorm1d):
    """Batch norm over (N, H, W) for each channel.

    A conv filter applies the same weights at every spatial position, so the
    statistics are pooled over positions too — one mean and variance per
    channel, not per pixel.  That makes it exactly BatchNorm1d applied to the
    (N*H*W, C) view, so the verified 1-D math is reused rather than rewritten.
    """

    def forward(self, x, training=True):
        n, c, h, w = x.shape
        self.nchw = x.shape
        flat = x.transpose(0, 2, 3, 1).reshape(-1, c)
        out = super().forward(flat, training=training)
        return out.reshape(n, h, w, c).transpose(0, 3, 1, 2)

    def backward(self, dout):
        n, c, h, w = self.nchw
        flat = dout.transpose(0, 2, 3, 1).reshape(-1, c)
        dx = super().backward(flat)
        return dx.reshape(n, h, w, c).transpose(0, 3, 1, 2)

    def __repr__(self):
        return f"BatchNorm2d({self.features})"
