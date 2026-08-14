"""Numerical gradient checking.

Hand-written backprop is the part of a from-scratch network that fails
silently: a wrong gradient still trains, just worse, and you blame the
learning rate for a week.  So every layer's analytic gradient is compared here
against a central finite difference

    df/dt  ~=  (f(t + h) - f(t - h)) / 2h

which is accurate to O(h^2).  Everything runs in float64 — in float32 the
subtraction above loses so many significant digits that the check tells you
nothing.

Run:  python gradcheck.py
"""

import numpy as np

from nn import (BatchNorm1d, BatchNorm2d, Conv2d, Dense, Dropout, Flatten,
                MaxPool2d, ReLU, SoftmaxCrossEntropy, Tanh, build_model)

H = 1e-5
RTOL = 1e-6
ATOL = 1e-8
DTYPE = np.float64


def grad_error(analytic, numeric):
    """Disagreement measured in units of the tolerance budget: < 1.0 passes.

    A plain relative error, |a-n| / (|a|+|n|), breaks down when the true
    gradient is legitimately zero — it divides finite-difference noise by
    finite-difference noise and reports something near 1.  The `ATOL` term is
    the floor that stops that, exactly as in np.allclose.
    """
    budget = ATOL + RTOL * np.maximum(np.abs(analytic), np.abs(numeric))
    return np.max(np.abs(analytic - numeric) / budget)


def numeric_grad(f, t):
    """d f(t) / d t by central difference, for a scalar-valued f."""
    grad = np.zeros_like(t)
    it = np.nditer(t, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        i = it.multi_index
        old = t[i]
        t[i] = old + H
        plus = f()
        t[i] = old - H
        minus = f()
        t[i] = old
        grad[i] = (plus - minus) / (2 * H)
        it.iternext()
    return grad


def reseed(module, seed=1234):
    """Freeze every stochastic layer so a finite difference sees one function.

    Without this, dropout draws a fresh mask on each probe and the difference
    quotient compares two different networks — it reports garbage whether the
    gradient is right or wrong.  Works on a bare layer or a whole model, so
    both the per-layer and end-to-end checks can use it.
    """
    for layer in getattr(module, "layers", [module]):
        if hasattr(layer, "rng"):
            layer.rng = np.random.default_rng(seed)


def check_layer(name, layer, x, seed=0):
    """Compare analytic vs numeric gradients wrt the input and every parameter.

    Trick: contract the layer output with a fixed random matrix to get a scalar
    `f = sum(out * w)`.  Then df/dx is exactly what backward(w) should return.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=layer.forward(x.copy(), training=True).shape)

    def fwd():
        reseed(layer)
        return float((layer.forward(x, training=True) * w).sum())

    reseed(layer)
    layer.forward(x, training=True)
    dx = layer.backward(w)

    results = [("dx", grad_error(dx, numeric_grad(fwd, x)))]
    for pname, p in layer.params.items():
        results.append((f"d{pname}",
                        grad_error(layer.grads[pname], numeric_grad(fwd, p))))

    worst = max(e for _, e in results)
    status = "PASS" if worst < 1.0 else "FAIL"
    detail = "  ".join(f"{k}={e:.2e}" for k, e in results)
    print(f"  [{status}] {name:<22} {detail}")
    return worst < 1.0


def check_loss(seed=0):
    """The fused softmax + cross-entropy gradient."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(7, 5)).astype(DTYPE)
    y = rng.integers(0, 5, size=7)
    loss = SoftmaxCrossEntropy()

    loss.forward(logits, y)
    analytic = loss.backward()
    numeric = numeric_grad(lambda: float(loss.forward(logits, y)), logits)

    err = grad_error(analytic, numeric)
    ok = err < 1.0
    print(f"  [{'PASS' if ok else 'FAIL'}] {'SoftmaxCrossEntropy':<22} dlogits={err:.2e}")
    return ok


def check_end_to_end(config, x_shape, seed=0):
    """The whole stack at once: if the chain rule is wired up wrong *between*
    layers, the per-layer checks above can still all pass."""
    rng = np.random.default_rng(seed)
    model = build_model(config, rng=rng, dtype=DTYPE)
    loss = SoftmaxCrossEntropy()

    x = rng.normal(size=x_shape).astype(DTYPE)
    y = rng.integers(0, config["num_classes"], size=x_shape[0])

    def fwd():
        # Same reseeding as check_layer.  Omitting it here silently restricted
        # this check to dropout-free configs — which meant the architecture
        # train.py actually ships (--dropout 0.2) was never checked at all.
        reseed(model)
        return float(loss.forward(model.forward(x, training=True), y))

    fwd()
    model.backward(loss.backward())

    ok = True
    for i, layer in enumerate(model.layers):
        for pname, p in layer.params.items():
            err = grad_error(layer.grads[pname], numeric_grad(fwd, p))
            ok &= err < 1.0
            print(f"  [{'PASS' if err < 1.0 else 'FAIL'}] "
                  f"{f'layer{i}.{type(layer).__name__}.{pname}':<24} {err:.2e}")
    return ok


MLP_NOBN = {"arch": "mlp", "input_dim": 6, "hidden": [5, 4], "num_classes": 3,
            "activation": "relu", "batchnorm": False, "dropout": 0.0}
MLP_BN = dict(MLP_NOBN, batchnorm=True)
CNN = {"arch": "cnn", "input_shape": [1, 8, 8], "channels": [2, 3],
       "kernel_size": 3, "fc_hidden": [5], "num_classes": 3,
       "activation": "relu", "batchnorm": True, "dropout": 0.0}
CNN_NOBN = dict(CNN, batchnorm=False)

# The shipped defaults use dropout, so check those too — a config nobody
# trains is a weak thing to verify.
MLP_SHIPPED = dict(MLP_BN, dropout=0.2)
CNN_SHIPPED = dict(CNN, dropout=0.2)


def check_mode_guards():
    """The contract backward() depends on: it follows a *training* forward.

    These paths cannot be finite-differenced — the whole point is that they
    raise rather than return a number — so they are asserted directly.
    """
    results = []

    bn = BatchNorm1d(4, dtype=DTYPE)
    x = np.random.default_rng(0).normal(size=(6, 4)).astype(DTYPE)
    bn.forward(x, training=True)
    bn.forward(x, training=False)
    try:
        bn.backward(np.ones((6, 4), dtype=DTYPE))
        results.append(("backward after eval forward rejected", False))
    except RuntimeError:
        results.append(("backward after eval forward rejected", True))

    try:
        BatchNorm1d(4, dtype=DTYPE).forward(x[:1], training=True)
        results.append(("training on a batch of 1 rejected", False))
    except ValueError:
        results.append(("training on a batch of 1 rejected", True))

    ok = True
    for label, passed in results:
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}")
    return ok


def main():
    rng = np.random.default_rng(0)
    ok = True

    print("layers")
    ok &= check_layer("Dense", Dense(6, 4, rng=rng, dtype=DTYPE),
                      rng.normal(size=(8, 6)).astype(DTYPE))
    # Offset away from 0 so no sample lands on ReLU's non-differentiable kink,
    # where a finite difference straddles the corner and disagrees by design.
    ok &= check_layer("ReLU", ReLU(),
                      rng.normal(size=(8, 6)).astype(DTYPE) + 0.5 * np.sign(
                          rng.normal(size=(8, 6))))
    ok &= check_layer("Tanh", Tanh(), rng.normal(size=(8, 6)).astype(DTYPE))
    ok &= check_layer("Dropout(0.5)", Dropout(0.5),
                      rng.normal(size=(8, 6)).astype(DTYPE))
    ok &= check_layer("BatchNorm1d", BatchNorm1d(6, dtype=DTYPE),
                      rng.normal(size=(8, 6)).astype(DTYPE) * 2.0 + 1.0)

    print("\nconv layers")
    ok &= check_layer("Conv2d(2,3,k=3,p=1)",
                      Conv2d(2, 3, 3, padding=1, rng=rng, dtype=DTYPE),
                      rng.normal(size=(2, 2, 5, 5)).astype(DTYPE))
    ok &= check_layer("Conv2d(2,3,k=3,s=2)",
                      Conv2d(2, 3, 3, stride=2, rng=rng, dtype=DTYPE),
                      rng.normal(size=(2, 2, 7, 7)).astype(DTYPE))
    # Random inputs make exact ties (where max's subgradient is ambiguous, and
    # a finite difference straddles the switch) a measure-zero event.
    ok &= check_layer("MaxPool2d(2)", MaxPool2d(2),
                      rng.normal(size=(2, 3, 6, 6)).astype(DTYPE))
    ok &= check_layer("MaxPool2d(3,stride=2)", MaxPool2d(3, stride=2),
                      rng.normal(size=(2, 2, 7, 7)).astype(DTYPE))
    ok &= check_layer("Flatten", Flatten(),
                      rng.normal(size=(3, 2, 4, 4)).astype(DTYPE))
    ok &= check_layer("BatchNorm2d", BatchNorm2d(3, dtype=DTYPE),
                      rng.normal(size=(4, 3, 5, 5)).astype(DTYPE) * 2.0 + 1.0)

    print("\nloss")
    ok &= check_loss()

    print("\nend to end, Dense -> ReLU -> ... -> loss (biases live)")
    ok &= check_end_to_end(MLP_NOBN, (9, 6))

    print("\nend to end, Dense -> BatchNorm -> ReLU -> ... -> loss")
    ok &= check_end_to_end(MLP_BN, (9, 6))

    print("\nend to end, Conv -> ReLU -> Pool -> ... -> Dense -> loss")
    ok &= check_end_to_end(CNN_NOBN, (4, 1, 8, 8))

    print("\nend to end, Conv -> BatchNorm2d -> ReLU -> Pool -> ... -> loss")
    ok &= check_end_to_end(CNN, (4, 1, 8, 8))

    print("\nend to end, the shipped MLP config (dropout 0.2)")
    ok &= check_end_to_end(MLP_SHIPPED, (9, 6))

    print("\nend to end, the shipped CNN config (dropout 0.2)")
    ok &= check_end_to_end(CNN_SHIPPED, (4, 1, 8, 8))

    print("\ntrain/eval mode contract")
    ok &= check_mode_guards()

    print("\nvalues are fractions of the tolerance budget "
          f"(atol={ATOL:g}, rtol={RTOL:g}); < 1.0 passes")
    print(("ALL GRADIENTS CORRECT" if ok else "SOME GRADIENTS ARE WRONG"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
