"""Runnable examples for :mod:`edgeless`.

Three self-contained demos, each a ``main_*`` function, highlighting what sets ``edgeless`` apart
from a plain convolution -- border-aware (normalized) smoothing, invalid-sample masking, native
channel/batch axes, and FFT speed over ``scipy.ndimage`` on batched work:

1. ``main_1d_normalized_blur``  -- a noisy sine: the border artifact of zero-padding, the
   border-aware ``'ignore'`` + normalize default, and an ``invalid_mask`` that drops aberrant
   samples.
2. ``main_2d_image_blur``       -- a border-aware 2-D Gaussian blur of an RGB image, treating the
   colour axis as a batch axis, next to the zero-padding border artifact.
3. ``main_3d_spot_detection``   -- a batched 3-D Laplacian-of-Gaussian blob detector on an
   anisotropic stack of volumes, timed against ``scipy.ndimage``.

Run everything with ``uv run python example/example.py``; each demo also writes its figure into
``example/images/``.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt  # type: ignore[import-untyped]
import numpy as np
import scipy.ndimage as ndi
from PIL import Image  # type: ignore[import-untyped]

from edgeless import gaussian_filter, gaussian_laplace

if TYPE_CHECKING:
    from collections.abc import Callable

IMAGES = Path(__file__).parent / "images"


def compute_time(f: Callable, n: int, *args: object, **kwargs: object) -> float:
    """Average wall-time of ``n`` calls to ``f`` after one warm-up (FFT planning + allocation)."""
    f(*args, **kwargs)  # Warm-up, not timed.
    elapsed = 0.0
    for _ in range(n):
        start = time.perf_counter()
        f(*args, **kwargs)
        elapsed += time.perf_counter() - start
    return elapsed / n


def show_and_close(fig: plt.Figure) -> None:
    """Show a figure, then free it (and its Tk objects).

    Requires a ``gc.collect()`` because of close does not free (because of cycle probably).
    Avoids ``RuntimeError: main thread is not in main loop`` + slowdown in the next example.
    """
    plt.show()
    plt.close(fig)
    gc.collect()


def main_1d_normalized_blur():
    """1-D border-aware Gaussian smoothing, the zero-padding border artifact, and invalid_mask."""
    rng = np.random.default_rng(0)
    n = 400
    x = np.linspace(0, 6 * np.pi, n)
    clean = 1.0 + 0.8 * np.sin(x)  # Positive DC level, so zero-padding "darkening" is visible.
    noisy = clean + rng.normal(0, 0.15, n)

    # A few aberrant samples (sensor glitches): large spikes we will mark invalid and drop.
    # Spread across the left/centre so none hide behind the upper-right legend.
    spiked = noisy.copy()
    spikes = np.linspace(30, 220, 6, dtype=int)
    spiked[spikes] += 6.0
    invalid_mask = np.zeros(n, dtype=bool)
    invalid_mask[spikes] = True

    sigma = 6.0
    # Same Gaussian, three boundary policies:
    constant = gaussian_filter(noisy, sigma, mode="constant", cval=0.0)  # Zero-padding: darkens edges.
    reflect = gaussian_filter(noisy, sigma, mode="reflect")  # scipy.ndimage default.
    normalized = gaussian_filter(noisy, sigma)  # edgeless default: 'ignore' + normalize (border-aware).

    # invalid_mask drops the spikes (a mask turns normalization on, so holes are re-weighted away).
    without_mask = gaussian_filter(spiked, sigma)
    with_mask = gaussian_filter(spiked, sigma, invalid_mask=invalid_mask)

    fig, (ax_top, ax_zoom) = plt.subplots(2, 1, figsize=(10, 7.8))

    ax_top.plot(x, spiked, color="0.75", lw=0.8, label="noisy + aberrant spikes")
    ax_top.plot(x, clean, color="black", lw=1.5, label="clean signal")
    ax_top.plot(x, without_mask, color="tab:orange", lw=1.5, ls="--", label="normalized, no mask (spikes leak in)")
    ax_top.plot(x, with_mask, color="tab:green", lw=2.0, label="normalized + invalid_mask (spikes dropped)")
    ax_top.scatter(x[spikes], spiked[spikes], color="tab:red", zorder=5, s=25, label="aberrant samples")
    ax_top.set_title("1-D Gaussian smoothing: an invalid_mask ignores aberrant samples and fills from neighbours")
    ax_top.legend(loc="upper right", fontsize=8)

    # Zoom on the right border: the clean signal keeps rising, but there is no data past the edge,
    # so every policy must guess (computed on the noisy signal, no spikes here). reflect and ignore
    # end up close, but differ at the very tip: reflect flattens (mirror -> zero slope), while ignore
    # stays a touch lower and keeps rising (it only averages the interior, so it lags the trend).
    z0 = n - 42
    border = slice(z0, n)
    xb = x[border]
    ax_zoom.plot(xb, clean[border], color="black", lw=1.5, label="clean (keeps rising)")
    ax_zoom.plot(xb, constant[border], color="tab:red", lw=2.0, label="constant / 0-pad (darkens)")
    ax_zoom.plot(xb, reflect[border], color="tab:blue", lw=1.8, ls="--", label="reflect (ndimage)")
    ax_zoom.plot(xb, normalized[border], color="tab:green", lw=2.0, label="ignore + normalize")
    ax_zoom.set_ylim(0.15, 1.12)
    ax_zoom.set_title("Right-border zoom: no data past the edge -- reflect flattens, ignore lags behind")
    ax_zoom.legend(loc="lower left", fontsize=8)

    arrow = {"arrowstyle": "->"}
    ax_zoom.annotate(
        "reflect: mirrors the data, so just past the\nedge it 'sees' a decrease -> slope ~ 0 (flattens)",
        xy=(x[-1], reflect[-1]),
        xytext=(xb[2], 1.0),
        color="tab:blue",
        fontsize=8,
        arrowprops={**arrow, "color": "tab:blue"},
    )
    ax_zoom.annotate(
        "ignore: averages only the interior\n('past') samples -> lags behind the rise",
        xy=(x[-8], normalized[-8]),
        xytext=(xb[6], 0.52),
        color="tab:green",
        fontsize=8,
        arrowprops={**arrow, "color": "tab:green"},
    )
    ax_zoom.annotate(
        "constant: 0-pad\n-> darkens",
        xy=(x[-1], constant[-1]),
        xytext=(xb[-15], 0.28),
        color="tab:red",
        fontsize=8,
        arrowprops={**arrow, "color": "tab:red"},
    )

    fig.tight_layout()
    fig.savefig(IMAGES / "signal_1d.png", dpi=120)
    show_and_close(fig)


def main_2d_image_blur():
    """Border-aware 2-D Gaussian blur of an RGB image (colour axis = batch), vs zero-padding."""
    with Image.open(IMAGES / "dog.jpeg") as im:
        image = np.asarray(im)  # (H, W, 3) uint8
    sigma = 15.0

    # Blur only the two spatial axes (0, 1); the channel axis (2) is *not* in `axes`.
    # So each channel is convolved independently (batched).
    # edgeless returns float, so clip back to the displayable [0, 255] uint8 range.
    def blur(mode, **kwargs):
        out = gaussian_filter(image, sigma=sigma, axes=(0, 1), mode=mode, **kwargs)
        return np.clip(out, 0, 255).astype(np.uint8)

    constant = blur("constant", cval=0.0)  # Zero-padding: a dark halo bleeds in at the borders.
    normalized = blur(None)  # Default 'ignore' + normalize: the borders keep their brightness.
    # An invalid_mask=... would fill dead-pixel / saturated regions the same way (omitted here).

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
    panels = [
        (image, "original"),
        (constant, f"constant / 0-pad (sigma={sigma:g})"),
        (normalized, f"ignore + normalize (sigma={sigma:g})"),
    ]
    for ax, (img, title) in zip(axs, panels, strict=True):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("2-D blur, only `mode` changes: zero-padding darkens the borders; the normalized default does not")
    fig.tight_layout()
    fig.savefig(IMAGES / "dog_blur.png", dpi=120)
    show_and_close(fig)


def main_3d_spot_detection():
    """Batched 3-D LoG blob detection on an anisotropic stack, timed against scipy.ndimage."""
    rng = np.random.default_rng(0)
    batch, nz, ny, nx = 5, 50, 300, 300
    sigma = (2.0, 6.0, 6.0)  # Anisotropy 1/3 (z is 3x coarser); spots ~ 6 x 18 x 18 voxels.
    axes = (1, 2, 3)  # Spatial axes; axis 0 (the 5 volumes) is the batch axis.

    # Synthesize bright Gaussian blobs over a noisy background (~90 MB for the float32 stack).
    # The larger the blobs, the larger edgeless's lead: its FFT cost is flat in kernel size, while
    # scipy's separable 1-D passes grow with it (here kernels are 17 x 49 x 49 voxels).
    n_spots = 32
    volumes = np.zeros((batch, nz, ny, nx), dtype=np.float32)
    for b in range(batch):
        centers = np.stack(
            (rng.integers(0, nz, n_spots), rng.integers(0, ny, n_spots), rng.integers(0, nx, n_spots)), axis=-1
        )
        volumes[b, centers[:, 0], centers[:, 1], centers[:, 2]] = 6000.0
    gaussian_filter(volumes, sigma=sigma, axes=axes, output=volumes)  # Impulses -> blobs.
    volumes += 0.5 * rng.standard_normal(volumes.shape, dtype=np.float32)

    # One batched edgeless call (axis 0 chunked + parallelized) vs one equally-batched scipy call.
    # mode=None keeps the border-aware default (derivative axes 'reflect', smoothing axes 'ignore').
    def edgeless_log():
        return gaussian_laplace(volumes, sigma, axes=axes, mode=None)

    # separable=False builds the full LoG kernel for a single N-D convolution: usually faster (one
    # data transform instead of ~d), at the cost of holding the whole spatial FFT at once.
    def edgeless_log_single():
        return gaussian_laplace(volumes, sigma, axes=axes, mode="reflect", separable=False)

    def scipy_log():
        return ndi.gaussian_laplace(volumes, sigma, axes=axes)

    # Correctness: with matched 'reflect' mode, edgeless reproduces scipy's LoG in the interior.
    e0 = gaussian_laplace(volumes[:1], sigma, axes=axes, mode=None)[0]
    s0 = ndi.gaussian_laplace(volumes[0], sigma)
    interior = (slice(10, 40), slice(30, 270), slice(30, 270))
    matches = bool(np.allclose(e0[interior], s0[interior], rtol=1e-3, atol=1e-3))

    t_edgeless = compute_time(edgeless_log, 3)
    t_single = compute_time(edgeless_log_single, 3)
    t_scipy = compute_time(scipy_log, 3)
    print(f"[3D] LoG on {batch} volumes of {(nz, ny, nx)}, sigma={sigma}")
    print(f"[3D]   edgeless separable (one batched call):  {t_edgeless * 1e3:7.0f} ms")
    print(f"[3D]   edgeless single-conv (separable=False): {t_single * 1e3:7.0f} ms")
    print(f"[3D]   scipy.ndimage (one batched call):       {t_scipy * 1e3:7.0f} ms")
    print(
        f"[3D]   speedup vs scipy: {t_scipy / t_edgeless:.1f}x separable / "
        f"{t_scipy / t_single:.1f}x single   interior matches scipy: {matches}"
    )

    # Bright blobs -> strong local MINIMA in the LoG. Detect per-volume minima below a threshold.
    log = edgeless_log()
    local_min = ndi.minimum_filter(log, size=(1, 5, 13, 13))
    threshold = log.mean() - 4.5 * log.std()
    detected = (log == local_min) & (log < threshold)

    b = batch // 2
    raw_proj = volumes[b].max(axis=0)  # z-max projection of the raw volume
    log_proj = log[b].min(axis=0)  # z-min projection of the LoG response (blobs are minima)
    spots = np.argwhere(detected[b])  # (k, 3) -> (z, y, x)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    axs[0].imshow(raw_proj, cmap="gray")
    axs[0].set_title("raw volume (z-max projection)", fontsize=10)
    axs[1].imshow(log_proj, cmap="gray")
    axs[1].set_title("LoG response (z-min projection)", fontsize=10)
    axs[2].imshow(raw_proj, cmap="gray")
    axs[2].scatter(spots[:, 2], spots[:, 1], s=220, facecolors="none", edgecolors="tab:red", linewidths=1.3)
    axs[2].set_title(f"{len(spots)} detected spots", fontsize=10)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(
        f"Batched 3-D LoG spot detection -- edgeless {t_edgeless * 1e3:.0f} ms vs "
        f"scipy {t_scipy * 1e3:.0f} ms ({t_scipy / t_edgeless:.1f}x)"
    )
    fig.tight_layout()
    fig.savefig(IMAGES / "log_spots.png", dpi=120)
    show_and_close(fig)


if __name__ == "__main__":
    main_1d_normalized_blur()
    main_2d_image_blur()
    main_3d_spot_detection()
