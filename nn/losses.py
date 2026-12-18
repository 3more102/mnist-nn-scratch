"""Loss functions."""

import numpy as np


class SoftmaxCrossEntropy:
    """Softmax and cross-entropy fused into one op.

    Fusing them is not just convenience.  Computed separately you take
    log(exp(z)) and lose precision, and the backward pass has to divide by a
    probability that may have underflowed to 0.  Fused, the gradient collapses
    to the famous `softmax(z) - onehot(y)`, which has no division in it at all.

    The returned gradient is already divided by the batch size, so the loss is
    a mean and the parameter gradients downstream are mean gradients.
    """

    def forward(self, logits, y):
        """logits: (N, C) float.  y: (N,) int labels.  Returns mean loss."""
        # A finite half-precision input can have a difference larger than
        # the half-precision maximum. Widen before both the shift and exp.
        if logits.dtype == np.float16:
            logits = logits.astype(np.float32)
        z = logits - logits.max(axis=1, keepdims=True)   # shift: exp never overflows
        log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))

        self.probs = np.exp(log_probs)
        self.y = y
        self.n = logits.shape[0]
        return -log_probs[np.arange(self.n), y].mean()

    def backward(self):
        dz = self.probs.copy()
        dz[np.arange(self.n), self.y] -= 1.0
        return dz / self.n
