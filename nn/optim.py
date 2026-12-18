"""Optimizers and learning-rate schedules.

Every optimizer takes the flat list of (param, grad) pairs from
`Sequential.parameters()` and mutates the params in place.  State (momentum
buffers, Adam moments) is indexed positionally, which is safe because
`parameters()` returns a stable order.
"""

import numpy as np


class SGD:
    """Stochastic gradient descent with optional momentum / Nesterov."""

    def __init__(self, params, lr=0.1, momentum=0.9, nesterov=False,
                 weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.weight_decay = weight_decay
        self.vel = [np.zeros_like(p) for p, _ in self.params]

    def step(self):
        for i, (p, g) in enumerate(self.params):
            d = g + self.weight_decay * p if self.weight_decay else g

            if self.momentum:
                v = self.vel[i]
                v *= self.momentum
                v += d
                # Nesterov looks one step ahead: apply the momentum that is
                # about to be applied anyway, then correct with the gradient.
                d = d + self.momentum * v if self.nesterov else v

            p -= self.lr * d


class Adam:
    """Adam with bias correction.

    m and v start at zero, which biases both low for the first few steps; the
    1 - beta**t divisions undo exactly that, which is why early steps are not
    tiny.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p) for p, _ in self.params]
        self.v = [np.zeros_like(p) for p, _ in self.params]
        # One scratch array per parameter.  Written naively, a step allocates
        # around six full-size temporaries per parameter; on the default MLP
        # that made the optimizer cost about as much as the whole forward and
        # backward pass put together, because every temporary is a fresh
        # page-zeroed allocation of an 800 KB array.
        self.buf = [np.empty_like(p) for p, _ in self.params]
        self.decayed = ([np.empty_like(p) for p, _ in self.params]
                        if weight_decay else None)
        self.t = 0

    def step(self):
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t

        # Fold both bias corrections into two scalars.  Multiplying numerator
        # and denominator of
        #     lr * (m / bc1) / (sqrt(v / bc2) + eps)
        # by sqrt(bc2) gives
        #     [lr * sqrt(bc2) / bc1] * m / (sqrt(v) + eps * sqrt(bc2))
        # — identical arithmetic, with the two elementwise divisions by bc1
        # and bc2 (and their temporaries) gone.
        root_bc2 = np.sqrt(bc2)
        alpha = self.lr * root_bc2 / bc1
        ehat = self.eps * root_bc2

        for i, (p, g) in enumerate(self.params):
            if self.weight_decay:
                d = self.decayed[i]
                np.multiply(p, self.weight_decay, out=d)
                d += g
            else:
                d = g

            m, v, buf = self.m[i], self.v[i], self.buf[i]
            m *= self.b1
            np.multiply(d, 1.0 - self.b1, out=buf)
            m += buf

            v *= self.b2
            np.multiply(d, d, out=buf)
            buf *= 1.0 - self.b2
            v += buf

            np.sqrt(v, out=buf)
            buf += ehat
            np.divide(m, buf, out=buf)
            buf *= alpha
            p -= buf


class CosineSchedule:
    """Zero-based cosine decay over the updates the training loop executes.

    The last warmup update, or update zero without warmup, is the peak.
    The final scheduled update reaches `min_lr` for runs of two or more
    updates. A one-update run uses `base_lr`.

    Warmup matters more than it looks: at step 0 Adam's variance estimate is
    based on a single gradient, so a full-size step early can be wildly wrong.
    """

    def __init__(self, base_lr, total_steps, warmup_steps=0, min_lr=0.0):
        self.base_lr = base_lr
        self.total_steps = max(1, total_steps)
        # Cap the warmup at half the run so both phases actually happen.  An
        # unclamped warmup longer than the run ramps the whole way and never
        # decays — and a warmup of exactly total_steps - 1 only reaches
        # base_lr on the final step, which is no better.  Short runs (small
        # --epochs, large --batch-size) hit this with the default --warmup 100.
        self.warmup_steps = min(warmup_steps, self.total_steps // 2)
        self.min_lr = min_lr

    def __call__(self, step):
        if self.warmup_steps and step < self.warmup_steps:
            return self.base_lr * (step + 1) / self.warmup_steps
        peak_step = max(0, self.warmup_steps - 1)
        final_step = self.total_steps - 1
        progress = (step - peak_step) / max(1, final_step - peak_step)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine
