"""Data augmentation: random warps applied per batch, at train time only.

MNIST digits arrive centred, upright, and size-normalised, so a network can get
away with memorising exact pixel positions.  Perturbing every image slightly on
every epoch means it effectively never sees the same input twice and has to
lean on shape instead.

Two warps live here.  `RandomAffine` moves the whole digit rigidly — rotate,
shift, scale.  `ElasticDistort` moves every pixel by its own smoothly-varying
amount, which bends strokes rather than transporting them, and is the closest
thing in this file to "another person's handwriting".  `Compose` chains them.

Flips are deliberately absent.  A mirrored 2 is not a 2, and a flipped 6 is a 9
carrying the wrong label — the standard augmentation that helps on natural
images actively poisons this dataset.

Run `python augment.py` to dump a before/after grid and eyeball it.
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def bilinear_sample(img, sy, sx, fill=0.0):
    """Sample NCHW `img` at fractional coordinates, one coordinate map per image.

    `sy`/`sx` are (N, P) source coordinates for P output pixels; the result is
    (N, C, P).  Reads that land outside the frame return `fill` rather than a
    clamped edge pixel, so a shifted digit gets background behind it instead of
    a smear of its own border.

    Shared by every warp in this file: a warp only has to say *where to read
    from*, and the sampling is done once, here, correctly.
    """
    n, c, h, w = img.shape
    flat = img.reshape(n, c, h * w)

    y0 = np.floor(sy)
    x0 = np.floor(sx)
    fy = (sy - y0)[:, None, :]
    fx = (sx - x0)[:, None, :]
    y0 = y0.astype(np.int64)
    x0 = x0.astype(np.int64)

    def tap(yy, xx):
        """One of the four corners, with out-of-frame reads set to `fill`."""
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        idx = np.clip(yy, 0, h - 1) * w + np.clip(xx, 0, w - 1)
        vals = np.take_along_axis(flat, idx[:, None, :], axis=2)
        return np.where(inside[:, None, :], vals, fill)

    top = tap(y0, x0)
    top = top + (tap(y0, x0 + 1) - top) * fx
    bot = tap(y0 + 1, x0)
    bot = bot + (tap(y0 + 1, x0 + 1) - bot) * fx
    return (top + (bot - top) * fy).astype(img.dtype)


def _as_images(x, c, h, w):
    """Interpret only the two documented batch layouts, without guessing axes."""
    if x.ndim == 2 and x.shape[1] == c * h * w:
        return x.reshape(x.shape[0], c, h, w)
    if x.ndim == 4 and x.shape[1:] == (c, h, w):
        return x
    raise ValueError(
        f"augmentation input geometry must be (N, {c * h * w}) or "
        f"(N, {c}, {h}, {w}), got {x.shape}"
    )


class RandomAffine:
    """Per-image random rotation, translation and scale.

    This is an *inverse* warp: for each output pixel we work out where to read
    from in the source and interpolate there.  Warping forward instead would
    scatter source pixels to non-integer destinations and leave holes in the
    result.

    Because the sampled distribution is symmetric about the identity, sampling
    the inverse map directly gives exactly the same family of output images as
    sampling a forward map and inverting it — so no matrix inversion is needed.
    """

    def __init__(self, image_shape, rotation=10.0, translate=2.0, scale=0.1,
                 fill=0.0):
        self.c, self.h, self.w = image_shape
        self.rotation = np.deg2rad(rotation)   # degrees in, radians internally
        self.translate = translate             # pixels
        self.scale = scale                     # fraction, so 0.1 -> 0.9x..1.1x
        self.fill = fill

        # Output pixel grid measured from the image centre.  Fixed for every
        # batch, so build it once.
        self.cy, self.cx = (self.h - 1) / 2.0, (self.w - 1) / 2.0
        yy, xx = np.meshgrid(np.arange(self.h, dtype=np.float32),
                             np.arange(self.w, dtype=np.float32), indexing="ij")
        self.gy = (yy - self.cy).ravel()
        self.gx = (xx - self.cx).ravel()

    def __call__(self, x, rng):
        """Augment a batch.  Accepts flat (N, C*H*W) or NCHW, returns the same."""
        shape_in = x.shape
        img = _as_images(x, self.c, self.h, self.w)
        n = img.shape[0]

        theta = rng.uniform(-self.rotation, self.rotation, n).astype(np.float32)
        s = rng.uniform(1.0 - self.scale, 1.0 + self.scale, n).astype(np.float32)
        ty = rng.uniform(-self.translate, self.translate, n).astype(np.float32)
        tx = rng.uniform(-self.translate, self.translate, n).astype(np.float32)

        # Rotation and scale folded into one 2x2, applied about the centre.
        cos, sin = np.cos(theta) * s, np.sin(theta) * s
        sy = cos[:, None] * self.gy + sin[:, None] * self.gx + self.cy + ty[:, None]
        sx = -sin[:, None] * self.gy + cos[:, None] * self.gx + self.cx + tx[:, None]

        return bilinear_sample(img, sy, sx, self.fill).reshape(shape_in)

    def __repr__(self):
        return (f"RandomAffine(rotation=+-{np.rad2deg(self.rotation):.0f}deg, "
                f"translate=+-{self.translate:g}px, "
                f"scale=1+-{self.scale:g})")


class ElasticDistort:
    """Simard-style elastic distortion: a smooth random displacement per pixel.

    Draw white noise for the two displacement components, blur it with a
    Gaussian, and read each output pixel from wherever its displacement points.
    The blur is what makes this useful: unsmoothed noise would just add
    speckle, while a large sigma approaches a global translation.  In between,
    neighbouring pixels move together but distant ones do not, which stretches
    and bends strokes the way different handwriting does.

    `alpha` is in **pixels of RMS displacement**, not the literature's raw
    scale factor.  Blurring a random field shrinks its variance by an amount
    that depends on sigma, so the usual `alpha=34, sigma=4` style constants
    silently change meaning the moment you touch sigma.  Dividing by the
    field's analytic standard deviation (computed once, in `__init__`) decouples
    the two: alpha=2 means about two pixels of movement whatever sigma is.

    The defaults come from looking at the output, not from a paper.  At
    sigma=4 the digits start breaking by alpha=1.5 — loops fill in, and an 8
    loses its waist.  At sigma=8 the field is so smooth it is nearly a global
    shift, which `RandomAffine` already covers, so it buys nothing.  sigma=6
    with alpha=1.5 bends strokes visibly while leaving every label intact.
    """

    def __init__(self, image_shape, alpha=1.5, sigma=6.0, fill=0.0):
        # sigma divides the kernel exponent, so 0 produces an all-NaN kernel,
        # an all-NaN normalisation constant, and silently NaN images — the
        # loss then goes NaN with nothing pointing back to here.
        if not sigma > 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        self.c, self.h, self.w = image_shape
        self.alpha = alpha                     # RMS displacement, pixels
        self.sigma = sigma                     # blur width, pixels
        self.fill = fill

        # 1-D Gaussian truncated at 4 sigma; the 2-D blur is two passes of it.
        self.radius = max(1, int(round(4 * sigma)))
        t = np.arange(-self.radius, self.radius + 1, dtype=np.float32)
        k = np.exp(-0.5 * (t / sigma) ** 2)
        self.kernel = (k / k.sum()).astype(np.float32)

        # Std of the blurred field, in closed form.  For independent inputs of
        # variance v smoothed by separable weights k, the output variance is
        # v * (sum k^2)^2; here v = 1/3, the variance of uniform(-1, 1).
        # Analytic rather than measured per batch, so the strength does not
        # wobble with batch size or couple images to their batch-mates.
        self.norm = float(np.sqrt(1.0 / 3.0) * (self.kernel ** 2).sum())

        # The blur is a fixed linear operator, so build it as a matrix per axis
        # instead of sliding the kernel at call time.  At 28 pixels with
        # sigma=6 the kernel is 49 taps — wider than the image — so the sliding
        # form is a dense operator wearing a sparse costume, and it costs 2*49
        # passes over the whole batch.  Materialised, each axis is one BLAS
        # matmul against a 28x28 matrix: same arithmetic, ~15x faster.
        self.blur_y = self._blur_matrix(self.h)
        self.blur_x = self._blur_matrix(self.w)

        yy, xx = np.meshgrid(np.arange(self.h, dtype=np.float32),
                             np.arange(self.w, dtype=np.float32), indexing="ij")
        self.gy, self.gx = yy, xx              # absolute, not centred

    def _blur_matrix(self, n):
        """Zero-padded 1-D Gaussian blur as an (n, n) matrix, so out = M @ f.

        Row y reads the kernel centred on y; taps that fall off the end are
        dropped rather than wrapped or clamped, which is what makes the field
        taper to zero at the frame edge.
        """
        j = np.arange(n)
        off = j[None, :] - j[:, None] + self.radius
        inside = (off >= 0) & (off < len(self.kernel))
        return np.where(inside, self.kernel[np.clip(off, 0, len(self.kernel) - 1)],
                        0.0).astype(np.float32)

    def _smooth(self, f):
        """Separable Gaussian blur over the last two axes of an (N, H, W) field."""
        return (self.blur_y @ f) @ self.blur_x.T

    def __call__(self, x, rng):
        shape_in = x.shape
        img = _as_images(x, self.c, self.h, self.w)
        n = img.shape[0]

        # Zero-padding in `_smooth` tapers the field towards the frame edge, so
        # the border moves less than the centre.  That suits centred digits:
        # the strokes get bent, the background stays put.
        scale = self.alpha / self.norm
        noise = rng.uniform(-1.0, 1.0, (2, n, self.h, self.w)).astype(np.float32)
        dy = self._smooth(noise[0]) * scale
        dx = self._smooth(noise[1]) * scale

        sy = (self.gy + dy).reshape(n, -1)
        sx = (self.gx + dx).reshape(n, -1)
        return bilinear_sample(img, sy, sx, self.fill).reshape(shape_in)

    def __repr__(self):
        return f"ElasticDistort(alpha={self.alpha:g}px, sigma={self.sigma:g})"


class Compose:
    """Chain warps, skipping any that are None.

    Each stage resamples, so chaining two costs two bilinear reads and softens
    strokes slightly more than one fused warp would.  Fusing the coordinate
    maps instead would avoid it, at the cost of every warp having to know about
    every other; at 28x28 with 2-3 pixel strokes the extra blur is not worth
    that coupling.
    """

    def __init__(self, *stages):
        self.stages = [s for s in stages if s is not None]

    def __call__(self, x, rng):
        for stage in self.stages:
            x = stage(x, rng)
        return x

    def __repr__(self):
        return " + ".join(repr(s) for s in self.stages) if self.stages else "none"


def build(image_shape, fill=0.0, affine=True, elastic=False, rotation=10.0,
          translate=2.0, scale=0.1, alpha=1.5, sigma=6.0):
    """Assemble the augmenter both train.py and evaluate.py ask for.

    Returns None when nothing is enabled, so callers can treat "no
    augmentation" as a plain absence rather than an identity object.
    """
    stages = []
    if affine:
        stages.append(RandomAffine(image_shape, rotation=rotation,
                                   translate=translate, scale=scale, fill=fill))
    if elastic:
        stages.append(ElasticDistort(image_shape, alpha=alpha, sigma=sigma,
                                     fill=fill))
    if not stages:
        return None
    return stages[0] if len(stages) == 1 else Compose(*stages)


def demo(path=None, n=8, seed=0):
    """Save a grid comparing the originals against each warp and the two chained."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import data

    path = path or os.path.join(HERE, "augmentation.png")
    d = data.load(flatten=False, seed=seed)
    # Background is 0 before normalisation, so the value to pad with after it
    # is whatever 0 maps to.  Filling with a literal 0.0 would paint a grey
    # border around every shifted digit.
    fill = d["fill"]

    affine = RandomAffine(d["image_shape"], fill=fill)
    elastic = ElasticDistort(d["image_shape"], fill=fill)
    both = Compose(affine, elastic)
    print(f"fill={fill:.4f}")

    rows = [("original", None), ("affine", affine), ("affine", affine),
            ("elastic", elastic), ("elastic", elastic), ("both", both)]

    rng = np.random.default_rng(seed)
    originals = d["x_train"][:n]

    fig, axes = plt.subplots(len(rows), n, figsize=(n * 1.2, len(rows) * 1.35))
    for col in range(n):
        axes[0, col].set_title(int(d["y_train"][col]), fontsize=9)

    for r, (label, warp) in enumerate(rows):
        batch = originals if warp is None else warp(originals, rng)
        for col in range(n):
            ax = axes[r, col]
            ax.imshow(batch[col].reshape(28, 28) * d["std"] + d["mean"],
                      cmap="gray_r", vmin=0, vmax=1)
            ax.axis("off")
        # axis("off") kills the ylabel, so write the row name into the margin.
        axes[r, 0].text(-0.35, 0.5, label, transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=9)

    fig.suptitle(f"{affine}\n{elastic}", fontsize=10)
    fig.tight_layout(rect=(0.02, 0, 1, 0.94))
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")


if __name__ == "__main__":
    demo()
