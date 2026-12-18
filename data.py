"""MNIST loading: download once, cache, normalise, split.

The file fetched is the standard 11 MB `mnist.npz` bundle (60k train / 10k
test, 28x28 uint8).  It is cached under `data/` so this only hits the network
the first time.
"""

import os
import urllib.request

import numpy as np

MIRRORS = [
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
    "https://s3.amazonaws.com/img-datasets/mnist.npz",
]

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CACHE = os.path.join(HERE, "data", "mnist.npz")


def download(path=DEFAULT_CACHE):
    """Fetch mnist.npz into `path` if it is not already there."""
    if os.path.exists(path):
        return path

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    errors = []
    for url in MIRRORS:
        try:
            print(f"downloading MNIST from {url} ...")
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, path)
            print(f"cached at {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
            return path
        except Exception as exc:                       # try the next mirror
            errors.append(f"{url}: {exc}")
            if os.path.exists(tmp):
                os.remove(tmp)

    raise RuntimeError("could not download MNIST:\n  " + "\n  ".join(errors))


def load(path=DEFAULT_CACHE, val_size=5000, seed=0, flatten=True,
         dtype=np.float32):
    """Return a dict of train / val / test splits, normalised.

    Pixels are scaled to [0, 1] then standardised with the *training* mean and
    std.  Using the training statistics on val and test is deliberate: at
    inference time you do not get to see the test set's statistics, so
    borrowing them would flatter the reported accuracy.
    """
    download(path)
    raw = np.load(path)
    x_train_full, y_train_full = raw["x_train"], raw["y_train"]
    x_test, y_test = raw["x_test"], raw["y_test"]

    # Do not silently discard extra labels or reinterpret a swapped image
    # shape as the training geometry just because the pixel counts match.
    for name, images, labels in (("train", x_train_full, y_train_full),
                                 ("test", x_test, y_test)):
        if images.ndim != 3:
            raise ValueError(f"{name} images must have shape (N, H, W)")
        if labels.ndim != 1:
            raise ValueError(f"{name} labels must be one-dimensional")
        if len(images) != len(labels):
            raise ValueError(f"{name} image and label counts must match")
    if x_test.shape[1:] != x_train_full.shape[1:]:
        raise ValueError("test image geometry must match train image geometry")

    # Shuffle before carving off a validation set — the raw file is not
    # guaranteed to be class-balanced at the tail.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x_train_full))
    x_train_full, y_train_full = x_train_full[order], y_train_full[order]

    if val_size > 0:
        x_val, y_val = x_train_full[:val_size], y_train_full[:val_size]
        x_train, y_train = x_train_full[val_size:], y_train_full[val_size:]
    else:
        x_val = np.empty((0,) + x_train_full.shape[1:], dtype=x_train_full.dtype)
        y_val = np.empty(0, dtype=y_train_full.dtype)
        x_train, y_train = x_train_full, y_train_full

    # Geometry read once, before any reshaping: `raw` is an NpzFile, which
    # decompresses on *every* subscript rather than caching, so asking it for
    # a shape re-inflates the whole 47 MB array.
    img_h, img_w = int(x_train_full.shape[1]), int(x_train_full.shape[2])

    def prep(x):
        x = x.astype(dtype) / 255.0
        # Conv layers want NCHW, so unflattened means (N, 1, 28, 28) — the
        # single channel is explicit rather than implied.  The flat width is
        # spelled out rather than inferred with -1, which NumPy cannot resolve
        # for the empty split that val_size=0 produces.
        return x.reshape(len(x), img_h * img_w) if flatten else x[:, None, :, :]

    x_train, x_val, x_test = prep(x_train), prep(x_val), prep(x_test)

    mean = x_train.mean()
    std = x_train.std()
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    return {
        "x_train": x_train, "y_train": y_train.astype(np.int64),
        "x_val": x_val, "y_val": y_val.astype(np.int64),
        "x_test": x_test, "y_test": y_test.astype(np.int64),
        "mean": float(mean), "std": float(std),
        "input_dim": int(x_train.shape[1]) if flatten else None,
        "input_shape": [int(s) for s in x_train.shape[1:]],
        # The image geometry, regardless of how the arrays are laid out — the
        # augmenter needs it even when the model is being fed flat vectors.
        "image_shape": [1, img_h, img_w],
        # The value a background pixel takes *after* normalisation.  Derived
        # here so callers do not each re-derive it from mean/std: a literal 0.0
        # would paint a grey border around every warped digit.
        "fill": float((0.0 - mean) / std),
        # Derived from every split, not just train: a class absent from the
        # training labels would otherwise size the output layer too small and
        # make that class unpredictable rather than merely unlearned.
        "num_classes": int(max(y_train.max(), y_test.max(),
                               y_val.max() if len(y_val) else 0)) + 1,
    }


def batches(x, y, batch_size, rng, min_size=1):
    """Yield shuffled (xb, yb) minibatches for one epoch.

    `min_size` drops a short final batch below that many samples.  It exists
    for BatchNorm, which cannot form a variance from a single sample: with the
    default 55,000-example split, a batch size of 3, 7, 9, 21 (and others)
    leaves exactly one example over, and that batch would otherwise contribute
    no gradient at all while corrupting the running statistics.
    """
    n = len(x)
    idx = rng.permutation(n)
    for start in range(0, n, batch_size):
        sel = idx[start:start + batch_size]
        if len(sel) < min_size:
            continue
        yield x[sel], y[sel]


if __name__ == "__main__":
    for flat in (True, False):
        d = load(flatten=flat)
        print(f"flatten={flat}")
        for split in ("train", "val", "test"):
            print(f"  {split:>5}: x={d['x_' + split].shape} "
                  f"y={d['y_' + split].shape}")
    print(f"normalised with mean={d['mean']:.4f} std={d['std']:.4f}")
    print("train label counts:", np.bincount(d["y_train"]))
