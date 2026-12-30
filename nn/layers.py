"""Layers, written against a single contract.

Every layer implements::

    forward(x, training=True) -> out
    backward(dout)            -> dx

`backward` must follow the matching `forward`, because layers cache pieces of
the forward pass to build their gradients.  Parameter gradients are written
into `self.grads` (overwritten, never accumulated) and handed to the optimizer
through `parameters()` as (param, grad) pairs.

Two invariants matter and are easy to break:

* Parameters are updated **in place** by the optimizer, so a layer's reference
  to its own array stays valid.  Never rebind `self.params[k]`.
* `self.buffers` holds non-learned state that still has to survive a save /
  load round trip (batch-norm running statistics).  Updated in place too.
"""

import numpy as np


class Layer:
    """Base class.  Holds the parameter / gradient / buffer bookkeeping."""

    def __init__(self):
        self.params = {}   # name -> ndarray, learned
        self.grads = {}    # name -> ndarray, same shape as params[name]
        self.buffers = {}  # name -> ndarray, not learned but persisted

    def forward(self, x, training=True):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError

    def parameters(self):
        """(param, grad) pairs, in a stable order, for the optimizer."""
        for name in self.params:
            yield self.params[name], self.grads[name]

    def __repr__(self):
        return f"{type(self).__name__}()"


class Dense(Layer):
    """Fully connected: y = x @ W + b.

    The last axis contains features; any preceding sample axes are
    preserved by forward and input gradients. Parameter gradients are summed
    over all samples, not averaged. The 1/N lands in the
    loss's backward pass instead, so exactly one place divides by the batch
    size.
    """

    def __init__(self, in_features, out_features, init="he", bias=True,
                 rng=None, dtype=np.float32):
        super().__init__()
        rng = np.random.default_rng() if rng is None else rng

        if init == "he":          # matched to ReLU: keeps activation variance ~1
            std = np.sqrt(2.0 / in_features)
        elif init == "lecun":     # matched to tanh / sigmoid
            std = np.sqrt(1.0 / in_features)
        elif init == "xavier":    # Glorot: balances forward and backward variance
            std = np.sqrt(2.0 / (in_features + out_features))
        else:
            raise ValueError(f"unknown init {init!r}")

        W = rng.normal(0.0, std, size=(in_features, out_features)).astype(dtype)
        self.params = {"W": W}
        self.grads = {"W": np.zeros_like(W)}

        # A bias in front of BatchNorm is dead weight: the norm subtracts the
        # batch mean, which cancels any constant shift exactly, so the bias
        # gets an identically-zero gradient and never moves.  Callers that put
        # a norm next pass bias=False rather than carrying the dead parameters.
        self.bias = bias
        if bias:
            b = np.zeros(out_features, dtype=dtype)
            self.params["b"] = b
            self.grads["b"] = np.zeros_like(b)

        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, training=True):
        self.x = x if training else None   # only backward reads it
        out = x @ self.params["W"]
        return out + self.params["b"] if self.bias else out

    def backward(self, dout):
        expected = self.x.shape[:-1] + (self.out_features,)
        if dout.shape != expected:
            raise ValueError(f"Dense gradient shape must be {expected}, got {dout.shape}")
        # Flatten sample axes only: the vector case is one sample, and a
        # zero-length sample axis contributes zero to both parameter gradients.
        samples = self.x.reshape(-1, self.in_features)
        grads = dout.reshape(-1, self.out_features)
        self.grads["W"][...] = samples.T @ grads
        if self.bias:
            self.grads["b"][...] = grads.sum(axis=0)
        return dout @ self.params["W"].T

    def __repr__(self):
        suffix = "" if self.bias else ", bias=False"
        return f"Dense({self.in_features}, {self.out_features}{suffix})"


class ReLU(Layer):
    """max(0, x).  The subgradient at exactly 0 is taken as 0.

    Caching the output rather than a boolean mask keeps the forward pass to a
    single fused traversal: `x > 0` followed by `x * mask` walks the tensor
    twice and allocates the mask in between.  `out > 0` recovers the mask
    exactly, since max(x, 0) > 0 exactly when x > 0.
    """

    def forward(self, x, training=True):
        out = np.maximum(x, 0)
        self.out = out if training else None
        return out

    def backward(self, dout):
        return dout * (self.out > 0)


class Tanh(Layer):
    def forward(self, x, training=True):
        self.out = np.tanh(x)
        return self.out

    def backward(self, dout):
        return dout * (1.0 - self.out * self.out)


class Dropout(Layer):
    """Inverted dropout: scaling happens at train time, so inference is a no-op.

    `p` is the probability of dropping a unit.
    """

    def __init__(self, p=0.5, rng=None):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be in [0, 1)")
        self.p = p
        self.rng = np.random.default_rng() if rng is None else rng
        self.mask = None

    def forward(self, x, training=True):
        if not training or self.p == 0.0:
            self.mask = None
            return x
        keep = 1.0 - self.p
        self.mask = (self.rng.random(x.shape) < keep).astype(x.dtype) / keep
        return x * self.mask

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask

    def __repr__(self):
        return f"Dropout(p={self.p})"


class BatchNorm1d(Layer):
    """Normalise each feature over the batch, then rescale with gamma/beta.

    At train time the batch statistics are used and folded into a running
    estimate; at eval time the running estimate is used, which is what makes a
    single test image give the same answer regardless of what it is batched
    with.
    """

    def __init__(self, features, momentum=0.9, eps=1e-5, dtype=np.float32):
        super().__init__()
        gamma = np.ones(features, dtype=dtype)
        beta = np.zeros(features, dtype=dtype)
        self.params = {"gamma": gamma, "beta": beta}
        self.grads = {"gamma": np.zeros_like(gamma), "beta": np.zeros_like(beta)}
        self.buffers = {
            "running_mean": np.zeros(features, dtype=dtype),
            "running_var": np.ones(features, dtype=dtype),
        }
        self.features = features
        self.momentum = momentum
        self.eps = eps
        self.trained_forward = False

    @staticmethod
    def _axes(x):
        """Axes to pool statistics over: everything except the feature axis.

        (N, C) reduces over N; (N, C, H, W) reduces over N, H and W, because a
        conv filter applies the same weights at every position so the position
        axes are more samples of the same feature.  Handling both here is what
        lets BatchNorm2d skip transposing NCHW into a 2-D view and back.
        """
        return (0,) + tuple(range(2, x.ndim))

    @staticmethod
    def _bshape(x):
        """Shape that broadcasts a per-feature vector against `x`."""
        return (1, -1) + (1,) * (x.ndim - 2)

    def forward(self, x, training=True):
        axes, bshape = self._axes(x), self._bshape(x)
        # Samples per feature: N for 2-D, N*H*W for NCHW.
        self.n = x.size // x.shape[1]

        if training:
            if self.n < 2:
                # A single sample has zero variance, so xhat is 0, the output
                # is a constant beta, and dx below comes out identically zero —
                # the batch trains nothing upstream while dragging running_var
                # toward 0 and corrupting every later eval-mode prediction.
                # Silent in every one of those ways, so refuse it instead.
                raise ValueError(
                    f"{type(self).__name__} needs at least 2 samples in "
                    f"training mode, got {self.n}; drop the last batch or "
                    f"choose a batch size that does not leave a remainder of 1")
            mu = x.mean(axis=axes)
            # Centre once and take the variance from that, rather than letting
            # np.var walk the array again to recompute the same mean and throw
            # away its own copy of x - mu.
            xc = x - mu.reshape(bshape)
            var = (xc * xc).mean(axis=axes)
            # In-place so the buffer arrays keep their identity for save/load.
            rm, rv = self.buffers["running_mean"], self.buffers["running_var"]
            rm *= self.momentum
            rm += (1.0 - self.momentum) * mu
            rv *= self.momentum
            rv += (1.0 - self.momentum) * var
        else:
            mu, var = self.buffers["running_mean"], self.buffers["running_var"]
            xc = x - mu.reshape(bshape)

        # backward's formula is only the derivative of the *batch-statistic*
        # path, so it needs to know which branch produced the cache.
        self.trained_forward = training
        self.std = np.sqrt(var + self.eps)
        xhat = xc / self.std.reshape(bshape)
        # Only backward reads xhat, and backward refuses to run after an
        # eval-mode forward anyway, so an eval pass should not pin a
        # full-size activation tensor for the rest of the epoch.
        self.xhat = xhat if training else None
        return (self.params["gamma"].reshape(bshape) * xhat
                + self.params["beta"].reshape(bshape))

    def backward(self, dout):
        if not self.trained_forward:
            # With frozen running statistics the layer is a plain affine map
            # and the true Jacobian is just gamma/std — the two batch-coupling
            # terms below do not exist.  Applying them anyway returns a wrong
            # gradient with no error, so say so rather than guess which the
            # caller meant.
            raise RuntimeError(
                f"{type(self).__name__}.backward() after an eval-mode "
                f"forward: the cached statistics are the running estimates, "
                f"not this batch's. Re-run forward(..., training=True).")

        axes, bshape = self._axes(dout), self._bshape(dout)
        dgamma = (dout * self.xhat).sum(axis=axes)
        dbeta = dout.sum(axis=axes)
        self.grads["gamma"][...] = dgamma
        self.grads["beta"][...] = dbeta

        # x feeds the output three ways: directly, through the batch mean, and
        # through the batch variance.  The last two are the two subtracted
        # terms — and they are exactly the gradients just computed:
        #   mean(dxhat)        == gamma * dbeta  / n
        #   mean(dxhat * xhat) == gamma * dgamma / n
        # since dxhat = dout * gamma.  Factoring gamma out front turns what
        # was two extra full-tensor reductions into two scalar-ish divides.
        dx = (self.params["gamma"] / self.std).reshape(bshape) * (
            dout
            - dbeta.reshape(bshape) / self.n
            - self.xhat * dgamma.reshape(bshape) / self.n)
        return dx

    def __repr__(self):
        return f"BatchNorm1d({self.features})"
