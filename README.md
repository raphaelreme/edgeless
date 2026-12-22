# edgeless

[![License](https://img.shields.io/github/license/raphaelreme/edgeless)](https://github.com/raphaelreme/edgeless/raw/main/LICENSE)
[![PyPi](https://img.shields.io/pypi/v/edgeless)](https://pypi.org/project/edgeless/)
[![Python](https://img.shields.io/pypi/pyversions/edgeless)](https://pypi.org/project/edgeless/)
[![Downloads](https://img.shields.io/pypi/dm/edgeless)](https://pypi.org/project/edgeless/)
[![Codecov](https://codecov.io/github/raphaelreme/edgeless/graph/badge.svg)](https://codecov.io/github/raphaelreme/edgeless)
[![Lint and Test](https://github.com/raphaelreme/edgeless/actions/workflows/tests.yml/badge.svg)](https://github.com/raphaelreme/edgeless/actions/workflows/tests.yml)



**edgeless** is a fast, FFT-based N-D convolution for NumPy that handles what lies *outside* your data properly.
Like `scipy.ndimage.convolve` it reproduces every boundary mode (`reflect`, `mirror`, `nearest`, `wrap`, `constant`)
to floating-point precision — and adds a border-aware default, a normalized convolution, and an invalid-sample mask,
all built on the same fast FFT engine.

## Features

- **`mode="ignore"` (the default)** — the outside of the array is *not* data. With `normalize=False` this is exactly zero padding; with `normalize=True` the border is ignored and the outputs near it are *re-weighted* by the part of the kernel that actually overlaps the data, so smoothing doesn't darken or distort your edges.
- **`invalid_mask`** — mark holes, NaNs or saturated samples to ignore. Used with `normalize=True`, their outputs (and their neighbours') become averages of the valid samples under a smoothing kernel, so holes get filled from valid data. (Without `normalize=True`, invalid samples are just replaced by 0 and still counted as ordinary data.)
- **Every `scipy.ndimage` mode**, with ndimage's conventions: a "same"-size output and kernel centre at `kernel[m // 2]`. For these modes normalization simply divides by the kernel sum.
- **Always returns float** (`float32` for `float32`-and-smaller input, else `float64`), and respects your `axes` order.
- **Batched, chunked, multithreaded** — axes you don't convolve over are batch axes, split into memory-bounded blocks and spread across your CPU cores.
- **Separable filtering** — `separable_convolve` applies a list of 1-D kernels, one per axis (reusing a single buffer), so an N-D separable filter costs N 1-D convolutions instead of one big N-D one. It's the engine behind `gaussian_filter`, `uniform_filter` (a box / moving-average filter), `gaussian_laplace` (a Laplacian of Gaussian) and `gaussian_gradient_magnitude` (a gradient magnitude of a Gaussian), and the building block for your own separable filters.

### What "normalize" means

`normalize=True` divides each output by the sum of the kernel weights that land on **valid** samples — i.e. *not* the ignored outside (`mode="ignore"`) and *not* any `invalid_mask` samples. For the plain ndimage modes with no mask, every sample under the kernel is valid, so this just divides by the kernel sum.

## Installation

edgeless needs only **numpy** and **scipy**.

### pip

```bash
pip install edgeless
```

### From source

```bash
git clone git@github.com:raphaelreme/edgeless.git  # OR https://github.com/raphaelreme/edgeless.git
cd edgeless
pip install .
```

## Usage

```python
import numpy as np
from edgeless import (
    convolve,
    correlate,
    gaussian_filter,
    gaussian_gradient_magnitude,
    gaussian_laplace,
    separable_convolve,
    uniform_filter,
)

image = 1.0 + np.random.default_rng(0).random((256, 256))

# N-D convolution with any kernel. mode="ignore" + normalize=True re-weights the borders.
yy, xx = np.ogrid[-7:8, -7:8]
disk = (yy**2 + xx**2 <= 7.0**2).astype(float)  # a uniform disk kernel
blurred = convolve(image, disk, normalize=True)

# Cross-correlation (convolution with a reversed kernel), like scipy.ndimage.correlate.
# `origin` shifts the kernel centre, also available on convolve / separable_* (default 0).
feature = np.random.default_rng(1).standard_normal((5, 5))
response = correlate(image, feature, mode="reflect", origin=(1, -1))

# Separable filter: one 1-D kernel per axis (here a box blur), border-aware by default.
box = np.ones(11) / 11
box_blurred = separable_convolve(image, [box, box], normalize=True)

# Separable Gaussian filter (like scipy.ndimage.gaussian_filter), border-aware by default.
smoothed = gaussian_filter(image, sigma=5.0)  # order 0 -> mode="ignore", normalized
grad_y = gaussian_filter(image, sigma=2.0, order=(1, 0))  # derivative -> mode="reflect", plain conv

# Separable uniform / box filter (like scipy.ndimage.uniform_filter), border-aware by default.
averaged = uniform_filter(image, size=5)  # mode="ignore", normalized moving average

# Laplacian of Gaussian (like scipy.ndimage.gaussian_laplace). separable=False builds the full LoG
# kernel for a single, usually faster, N-D convolution (at the cost of more memory).
log = gaussian_laplace(image, sigma=2.0)  # separable, mode="reflect" by default
log_fast = gaussian_laplace(image, sigma=2.0, separable=False)

# Gradient magnitude of a Gaussian (like scipy.ndimage.gaussian_gradient_magnitude): the root of the
# summed squared order-1 derivatives (Separable)
grad_mag = gaussian_gradient_magnitude(image, sigma=2.0)  # mode="reflect" by default
```

## Why it's fast (and light)

- **FFTs scale with the kernel.** The cost barely depends on the kernel size, so edgeless is usually much faster than `scipy.ndimage` — especially in 2-D and 3-D with large kernels — while matching it to floating-point precision (the exception is small 1-D kernels, where direct convolution wins).
- **Both levels are parallel.** Blocks run across your CPU cores, and the cores left over go to `scipy.fft`'s own threads. `scipy.signal.fftconvolve` parallelizes neither the FFTs nor over chunks.
- **Boundaries are handled per block, internally.** Each mode's padding is cut to the minimum the FFT needs, applied inside the engine. To get the same boundary handling out of `scipy.signal.fftconvolve` you'd have to pad the whole array yourself first, which is costly in time and memory.
- **Normalization is cheap.** With no mask it is precomputed and applied directly — no second FFT. With a mask it costs one more FFT (of the validity map) that reuses the same buffers.

## Benchmarks

[`benchmark/`](benchmark/README.md) holds a reproducible suite that sweeps the kernel size (for `convolve`) and the filter's own knob — `sigma` / box `size` (for the filters) — and times/memory-profiles edgeless against both scipy backends (`float32`, all cores):

- **vs `scipy.signal.fftconvolve`** (the fastest FFT baseline): roughly on par in 1-D, up to **~4×** faster in 2-D / 3-D and batched work — using **3–5× less memory** and with built-in boundary modes it lacks.
- **vs `scipy.ndimage`**: the FFT cost is flat in kernel size while ndimage's direct passes climb, so the lead grows from **~2×** at small kernels to **~20–70×** at large `sigma` (the uniform box, ndimage's O(1) running sum, is the one modest case at ~1.5–3×).

See the detailed write-ups and figures: the [convolution benchmark](benchmark/README.md#convolution-benchmark) and the [filter benchmark](benchmark/README.md#filter-benchmark). Reproduce with `uv run python -m benchmark.convolution_benchmark` / `uv run python -m benchmark.filter_benchmark`.

## Caveats — negative / derivative kernels with `normalize=True`

Normalization divides by a sum of kernel weights, which is only well-behaved for **non-negative** kernels:

- If the kernel sums to ~0 (any **derivative** kernel), `convolve` raises `ValueError` — no output would be correct.
- If the kernel has negative weights but sums away from 0, individual outputs whose local valid weight lands near 0 become `NaN` (tunable via `weight_rtol`).

Rule of thumb: keep `normalize=True` for non-negative smoothing kernels, and use `normalize=False` for derivative or negative kernels. (`gaussian_filter` applies this for you: derivative orders are never normalized.)

## Examples

See the [`example/`](example/) folder (`uv run python example/example.py`) for three runnable demos:

- **1-D** — border-aware smoothing of a noisy sine, the zero-padding border artifact, and an
  `invalid_mask` that drops aberrant samples.
- **2-D** — a border-aware Gaussian blur of an RGB image (colour axis as a batch axis) next to the
  zero-padding border artifact.
- **3-D** — a batched Laplacian-of-Gaussian spot detector on an anisotropic stack of volumes, ~5×
  faster than an equally-batched `scipy.ndimage.gaussian_laplace` (the FFT cost is flat in kernel
  size, so the lead grows with the blob size).

| 1-D border artifact & mask | 2-D border-aware blur | Batched 3-D LoG spots |
|---|---|---|
| ![1-D](example/images/signal_1d.png) | ![2-D](example/images/dog_blur.png) | ![3-D](example/images/log_spots.png) |

## Contributing

Contributions are very welcome — bug reports, documentation, examples, feature requests or code changes.
See the [contributing guide](.github/CONTRIBUTING.md) for the dev setup (`uv`), the lint / type-check /
test commands, and PR conventions. Feel free to open an issue or a draft PR.

## License

edgeless is released under the MIT License — see [LICENSE](LICENSE).
