# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1]

### Added

- **`gaussian_gradient_magnitude`** — an N-D gradient magnitude of a Gaussian (the root of the summed
  squared order-1 Gaussian derivatives) matching `scipy.ndimage.gaussian_gradient_magnitude`. Always
  separable (the square-sum-root is non-linear, so there is no single-convolution form), built on
  `gaussian_filter`. The public API grows from seven to eight functions.

## [0.2.0] - 2026-12-21

This release grows the public API from two functions (`convolve`, `gaussian_filter`) to seven,
turning `edgeless` from a single border-aware convolution into a small family of border-aware
filters built on a shared separable engine.

### Added

- **`correlate`** — cross-correlation counterpart of `convolve` (a reversed kernel with a mapped
  `origin`), matching `scipy.ndimage.correlate` for odd and even kernels and per-axis origins.
- **`separable_convolve`** — a general separable N-D convolution (one 1-D `convolve` per axis,
  ping-ponging in place through a single buffer), the engine for any separable filter. Supports
  per-axis `mode`/`cval`/`normalize`/`origin` and the normalized masked path.
- **`separable_correlate`** — the separable cross-correlation counterpart.
- **`uniform_filter`** — a separable box / moving-average filter matching
  `scipy.ndimage.uniform_filter`, including the one-sample shift of even-sized boxes.
- **`gaussian_laplace`** — an N-D Laplacian of Gaussian (sum of order-2 Gaussian derivatives)
  matching `scipy.ndimage.gaussian_laplace`, with a separable (default, memory-bounded) and a faster
  single-convolution (`separable=False`) implementation behind the `separable=` flag.
- **`origin` argument on `convolve`** — per-axis kernel offset for non-centred kernels (range
  `-(m//2) <= o <= (m-1)//2`), matching `scipy.ndimage`. This is what lets `correlate` be expressed
  as a flipped-kernel `convolve`.
- **Optional per-axis `truncate`** for `gaussian_filter`.
- **Optional per-axis `cval`** for `gaussian_filter`.
- A filtering benchmark suite comparing `edgeless` filters against `scipy.ndimage`
  (speed and memory), with generated plots.
- An extensive unit-test suite for `convolve`, plus equivalence tests for `correlate`,
  `separable_convolve`, `uniform_filter`, and `gaussian_laplace`.

### Changed

- **Public API: 2 → 7 functions.** `convolve`, `correlate`, `separable_convolve`,
  `separable_correlate`, `gaussian_filter`, `uniform_filter`, `gaussian_laplace` are all re-exported
  from the top-level `edgeless` package.
- **`gaussian_filter` moved from `edgeless.gaussian` to `edgeless.filters`.** The top-level import
  `from edgeless import gaussian_filter` is unchanged, but the `edgeless.gaussian` submodule no
  longer exists — import directly from `edgeless` (or `edgeless.filters`). The filter was also
  refactored to be a thin specialization of `separable_convolve`.
- **Masked `gaussian_filter` is now solved as two separable convolutions**
  (`conv(data*valid, G) / conv(valid, G)` as `2·N` plain 1-D passes divided once) instead of a full
  N-D convolution, keeping memory bounded.

### Fixed

- Correct auto-detection of derivative-like kernels when `normalize=True`: the DC-leak check now
  compares `|Σk|` against the kernel's L1 norm (previously it compared the L1 norm against itself,
  so odd-order derivative kernels were never recognised).

[0.2.0]: https://github.com/raphaelreme/edgeless/compare/v0.1.1...v0.2.0
