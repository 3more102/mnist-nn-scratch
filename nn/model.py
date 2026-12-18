"""The Sequential container plus the MLP factory and checkpoint I/O."""

import json

import numpy as np

from .conv import BatchNorm2d, Conv2d, Flatten, MaxPool2d, out_size
from .layers import BatchNorm1d, Dense, Dropout, ReLU, Tanh

ACTIVATIONS = {"relu": ReLU, "tanh": Tanh}


class Sequential:
    """Runs layers forward in order and backward in reverse."""

    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x, training=True):
        for layer in self.layers:
            x = layer.forward(x, training=training)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def parameters(self):
        """Flat, stably ordered list of (param, grad) pairs."""
        return [pair for layer in self.layers for pair in layer.parameters()]

    def num_parameters(self):
        return sum(p.size for p, _ in self.parameters())

    def predict(self, x, batch_size=1000):
        """Argmax class ids, evaluated in eval mode and in chunks."""
        out = np.empty(x.shape[0], dtype=np.int64)
        for i in range(0, x.shape[0], batch_size):
            chunk = x[i:i + batch_size]
            out[i:i + batch_size] = self.forward(chunk, training=False).argmax(axis=1)
        return out

    # ---- checkpointing -------------------------------------------------

    def state_dict(self):
        """A *snapshot* of the weights, detached from the live arrays.

        The copies matter: every optimizer here mutates parameters in place, so
        handing out the live arrays would make `best = model.state_dict()` a
        pointer to whatever the model becomes later, not to the best epoch.
        """
        state = {}
        for i, layer in enumerate(self.layers):
            for name, arr in layer.params.items():
                state[f"{i}.p.{name}"] = arr.copy()
            for name, arr in layer.buffers.items():
                state[f"{i}.b.{name}"] = arr.copy()
        return state

    def load_state_dict(self, state):
        updates = []
        for i, layer in enumerate(self.layers):
            for kind, arrays in (("p", layer.params), ("b", layer.buffers)):
                for name, target in arrays.items():
                    key = f"{i}.{kind}.{name}"
                    source = np.asarray(state[key])
                    if source.shape != target.shape:
                        raise ValueError(
                            f"Checkpoint array {key} has shape {source.shape}, "
                            f"expected {target.shape}")
                    updates.append((target, source))

        # Reject missing or incompatible shapes before touching live state.
        # Keep array identities so existing optimizers still hold the weights.
        for target, source in updates:
            target[...] = source

    def __repr__(self):
        inner = "\n  ".join(repr(l) for l in self.layers)
        return f"Sequential(\n  {inner}\n)"


def build_mlp(config, rng=None, dtype=np.float32):
    """Build an MLP from a plain-dict config.

    The config is stored alongside the weights in the checkpoint, so evaluation
    can rebuild the exact architecture without being told about it.
    """
    rng = np.random.default_rng() if rng is None else rng
    act_name = config.get("activation", "relu")
    act = ACTIVATIONS[act_name]
    init = "he" if act_name == "relu" else "lecun"

    use_bn = bool(config.get("batchnorm"))

    layers = []
    prev = config["input_dim"]
    for width in config["hidden"]:
        # No bias when a norm follows — it would cancel out exactly.
        layers.append(Dense(prev, width, init=init, bias=not use_bn, rng=rng,
                            dtype=dtype))
        if use_bn:
            layers.append(BatchNorm1d(width, dtype=dtype))
        layers.append(act())
        if config.get("dropout", 0.0):
            layers.append(Dropout(config["dropout"], rng=rng))
        prev = width

    layers.append(Dense(prev, config["num_classes"], init="lecun", rng=rng,
                        dtype=dtype))
    return Sequential(*layers)


def build_cnn(config, rng=None, dtype=np.float32):
    """Build a conv stack followed by a dense head.

    Each block is Conv -> (BatchNorm) -> activation -> MaxPool(2), so the
    spatial size halves per block while the channel count grows.  Kernels use
    'same' padding (pad = k // 2), which keeps the pooling the only thing that
    changes resolution — much easier to reason about than letting every conv
    shave pixels off the border.
    """
    rng = np.random.default_rng() if rng is None else rng
    act_name = config.get("activation", "relu")
    act = ACTIVATIONS[act_name]
    init = "he" if act_name == "relu" else "lecun"
    use_bn = bool(config.get("batchnorm"))
    kernel = config.get("kernel_size", 5)
    pad = kernel // 2

    channels_in, height, width = config["input_shape"]

    layers = []
    prev = channels_in
    for out_ch in config["channels"]:
        layers.append(Conv2d(prev, out_ch, kernel, padding=pad,
                             bias=not use_bn, init=init, rng=rng, dtype=dtype))
        if use_bn:
            layers.append(BatchNorm2d(out_ch, dtype=dtype))
        layers.append(act())
        layers.append(MaxPool2d(2))
        # Ask the same helper the conv itself uses rather than assuming the
        # padding preserved the size: pad = k // 2 is only size-preserving for
        # ODD kernels — an even kernel adds a pixel, and the assumption would
        # silently compute the wrong Flatten width below.
        height = out_size(out_size(height, kernel, 1, pad), 2, 2, 0)
        width = out_size(out_size(width, kernel, 1, pad), 2, 2, 0)
        prev = out_ch

    layers.append(Flatten())
    features = prev * height * width

    for hidden in config.get("fc_hidden", []):
        layers.append(Dense(features, hidden, init=init, bias=not use_bn,
                            rng=rng, dtype=dtype))
        if use_bn:
            layers.append(BatchNorm1d(hidden, dtype=dtype))
        layers.append(act())
        if config.get("dropout", 0.0):
            layers.append(Dropout(config["dropout"], rng=rng))
        features = hidden

    layers.append(Dense(features, config["num_classes"], init="lecun",
                        rng=rng, dtype=dtype))
    return Sequential(*layers)


BUILDERS = {"mlp": build_mlp, "cnn": build_cnn}


def build_model(config, rng=None, dtype=np.float32):
    """Dispatch on config['arch'].  Older checkpoints have no 'arch' key and
    are all MLPs, so that is the default."""
    arch = config.get("arch", "mlp")
    if arch not in BUILDERS:
        raise ValueError(f"unknown arch {arch!r}, expected one of {list(BUILDERS)}")
    return BUILDERS[arch](config, rng=rng, dtype=dtype)


def checkpoint_path(path):
    """Normalise to the name `np.savez` will actually write.

    `np.savez` appends `.npz` when the path lacks it, so a caller that saves to
    `foo` and later loads `foo` is naming two different files — and only finds
    out after a full training run.  Everything here agrees on one name instead.
    """
    return path if path.endswith(".npz") else path + ".npz"


def save_checkpoint(path, model, config, extra=None):
    """Write the weights and return the path actually written."""
    path = checkpoint_path(path)
    payload = dict(model.state_dict())
    payload["__config__"] = np.array(json.dumps(config))
    payload["__extra__"] = np.array(json.dumps(extra or {}))
    np.savez(path, **payload)
    return path


def load_checkpoint(path):
    """Returns (model, config, extra) with the weights already loaded."""
    data = np.load(path, allow_pickle=False)
    config = json.loads(str(data["__config__"]))
    extra = json.loads(str(data["__extra__"]))
    model = build_model(config)
    model.load_state_dict({k: data[k] for k in data.files
                           if not k.startswith("__")})
    return model, config, extra
