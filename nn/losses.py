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
        if logits.ndim != 2 or 0 in logits.shape:
            raise ValueError("logits must be a non-empty (N, C) array")
        y = np.asarray(y)
        if y.shape != (logits.shape[0],) or not np.issubdtype(y.dtype, np.integer):
            raise ValueError("labels must be a 1-D integer array with one label per row")
        if np.any(y < 0) or np.any(y >= logits.shape[1]):
            raise ValueError("labels must be in [0, number of classes)")

        z = logits - logits.max(axis=1, keepdims=True)   # shift: exp never overflows
        log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))

        self.probs = np.exp(log_probs)
        self.y = y.copy()
        self.n = logits.shape[0]
        return -log_probs[np.arange(self.n), y].mean()

    def backward(self):
        dz = self.probs.copy()
        dz[np.arange(self.n), self.y] -= 1.0
        return dz / self.n
