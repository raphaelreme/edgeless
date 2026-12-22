"""Concrete named filters, built on :mod:`edgeless.separable`.

Ready-made specializations of the separable engine (:func:`edgeless.separable.separable_convolve` /
:func:`edgeless.separable.separable_correlate`, themselves one 1-D :func:`edgeless.convolve.convolve`
/ :func:`edgeless.convolve.correlate` per axis). Each builds its per-axis 1-D kernels, picks the
per-axis ``mode``/``normalize`` defaults, then delegates -- so every filter inherits edgeless's
parallel block-FFT engine, border-aware default, normalization and invalid-sample mask.

Currently:

* :func:`gaussian_filter` -- a separable Gaussian filter, roughly the ``scipy.ndimage.gaussian_filter``
  interface. Builds each 1-D kernel with the vendored :func:`_gaussian_kernel1d` (copied from
  ``scipy.ndimage._filters``; keep it in sync -- its centring/orientation are what make the output
  match ``ndi.gaussian_filter``).
* :func:`uniform_filter` -- a separable uniform (box / moving-average) filter, roughly the
  ``scipy.ndimage.uniform_filter`` interface.
* :func:`gaussian_laplace` -- an N-D Laplacian of Gaussian (the sum over the filtered axes of the
  order-2 Gaussian derivative), roughly the ``scipy.ndimage.gaussian_laplace`` interface. Offers a
  separable implementation (``d`` order-2 :func:`gaussian_filter` passes, the default) and a faster
  single :func:`edgeless.convolve.convolve` with the full Laplacian-of-Gaussian kernel.
* :func:`gaussian_gradient_magnitude` -- an N-D gradient magnitude of a Gaussian (the square-root of
  the sum over the filtered axes of the squared order-1 Gaussian derivative), roughly the
  ``scipy.ndimage.gaussian_gradient_magnitude`` interface. A separable Gaussian-based filter built on
  :func:`gaussian_filter`.

This module is expected to grow with further filters.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np

from edgeless._validation import _validate_invalid_mask, _validate_mode, _validate_output
from edgeless.convolve import convolve
from edgeless.separable import _normalize_sequence, _resolve_axes, separable_convolve, separable_correlate

if TYPE_CHECKING:
    from collections.abc import Sequence

    from edgeless._modes import PaddingMode

# Axes whose sigma is below this are treated as identity and skipped, as in scipy.ndimage.
_SIGMA_EPS = 1e-15

# A derivative (order >= 1) kernel must annihilate DC (sum ~ 0). :func:`gaussian_laplace` rejects a
# filtered axis whose order-2 kernel leaks more than this fraction of its L1 weight into the sum
# (|sum| > rtol * sum|.|), i.e. a sigma too small for the grid to resolve the Gaussian's curvature
# (~ sigma < 0.5). Matches, loosely, the derivative detection in ``_check_kernel_for_normalization``.
_DERIVATIVE_DC_RTOL = 1e-1


def _gaussian_kernel1d(sigma: float, order: int, radius: int) -> np.ndarray:
    """1-D Gaussian (or Gaussian-derivative) kernel of size ``2 * radius + 1``, centred at ``radius``.

    Copied from ``scipy.ndimage._filters._gaussian_kernel1d``.
    """
    if order < 0:
        raise ValueError("`order` must be non-negative")
    exponent_range = np.arange(order + 1)
    sigma2 = sigma * sigma
    x = np.arange(-radius, radius + 1)
    phi_x = np.exp(-0.5 / sigma2 * x**2)
    phi_x = phi_x / phi_x.sum()

    if order == 0:
        return phi_x

    # f(x) = q(x) phi(x) = q(x) exp(p(x)); f'(x) = (q'(x) + q(x) p'(x)) phi(x), with p'(x) = -1/sigma**2.
    # Apply the operator q' + q p' `order` times to the coefficients of q(x) = 1 (matrix form).
    q = np.zeros(order + 1)
    q[0] = 1
    d_mat = np.diag(exponent_range[1:], 1)  # q -> q'
    p_mat = np.diag(np.ones(order) / -sigma2, -1)  # q -> q p'
    q_deriv = d_mat + p_mat
    for _ in range(order):
        q = q_deriv.dot(q)
    q = (x[:, None] ** exponent_range).dot(q)
    return q * phi_x


def _uniform_kernel1d(size: int) -> np.ndarray:
    """1-D box (moving-average) kernel ``ones(size) / size``.

    Fed to :func:`separable_correlate` (``origin=0``), which centres it exactly like
    ``scipy.ndimage.uniform_filter`` -- including the one-sample shift an even box needs, handled by
    :func:`edgeless.convolve.correlate`'s origin mapping rather than here.
    """
    if size < 1:
        raise ValueError("`size` must be a positive integer")
    return np.full(size, 1.0 / size)


def _resolve_mode(mode: PaddingMode | None, order: int) -> PaddingMode:
    """The per-axis default for ``mode=None``: 'ignore' to smooth (order 0), 'reflect' to differentiate."""
    if mode is not None:
        return mode
    return "ignore" if order == 0 else "reflect"


def gaussian_filter(  # noqa: PLR0913
    data: np.ndarray,
    sigma: float | Sequence[float],
    *,
    order: int | Sequence[int] = 0,
    truncate: float | Sequence[float] = 4.0,
    axes: tuple[int, ...] | None = None,
    mode: PaddingMode | Sequence[PaddingMode | None] | None = None,
    cval: float | Sequence[float] = 0.0,
    invalid_mask: np.ndarray | None = None,
    output: np.ndarray | None = None,
    workers: int | None = None,
    chunk_bytes: int = 16 * 2**20,
    weight_rtol: float | None = None,
) -> np.ndarray:
    """Separable N-D Gaussian filter: a Gaussian specialization of :func:`separable_convolve`.

    Computes the same result as ``scipy.ndimage.gaussian_filter`` (same 1-D kernels, same kernel
    size ``2 * round(truncate * sigma) + 1`` per axis) for its boundary modes, but through
    edgeless's :func:`convolve` -- so it inherits the parallel block-FFT engine, border
    normalization and invalid-sample support. It builds each 1-D Gaussian kernel, picks the per-axis
    ``mode``/``normalize`` defaults below, then delegates to :func:`separable_convolve`.

    Separable: the N-D Gaussian is applied as N 1-D convolutions (one per filtered axis) instead of
    a single N-D convolution. An ``invalid_mask`` keeps the separable cost: the numerator
    ``conv(data * valid, G)`` and the weights ``conv(valid, G)`` are each one 1-D pass per axis,
    divided once at the end (two passes per axis instead of one, see module docstring).

    Per-axis defaults (``mode=None``): a smoothing axis (``order=0``) uses ``mode='ignore'`` and is
    normalized -- the border is re-weighted by the kernel weight falling inside the array instead of
    being pulled towards 0.
    A derivative axis (``order >= 1``) falls back to ndimage's ``mode='reflect'`` as a standard
    convolution. Pass ``mode='constant'`` (with the default ``cval=0``) for a true zero-padded Gaussian.

    ``sigma``, ``order``, ``truncate``, ``mode`` and ``cval`` may be given per axis (a sequence
    matching ``axes``) or as a single value shared by all axes. Axes with ``sigma <= 1e-15`` are
    skipped (identity).

    Args:
        data (np.ndarray): Input d-dimensional array with any real dtype.
            Shape: (n1, ..., nd), dtype: floating | integer.
        sigma (float | Sequence[float]): Standard deviation of the Gaussian, as a single value for
            every filtered axis or a sequence matching ``axes``.
        order (int | Sequence[int]): Derivative order per axis (0 = Gaussian smoothing, >= 1 = that
            derivative of a Gaussian). A single value applies to every axis. A derivative axis is a
            plain convolution (never normalized, ``'reflect'`` padding by default), since derivative
            kernels are not meant for normalization.
            Default: 0.
        truncate (float | Sequence[float]): Truncate the kernel at this many standard deviations
            (the radius is ``int(truncate * sigma + 0.5)``).
            Default: 4.0.
        axes (tuple[int, ...] | None): Axes to filter.
            Default: None (all axes).
        mode (PaddingMode | Sequence[PaddingMode | None] | None): Boundary handling per axis (see
            :func:`edgeless.convolve.convolve`). ``None`` (the default) resolves per axis from
            ``order``: ``'ignore'`` for a smoothing axis (``order=0``, border re-weighting) and
            ``'reflect'`` for a derivative axis (``order>=1``, matching ``scipy.ndimage``).
            Default: ``None``.
        cval (float | Sequence[float]): Value outside the array in ``'constant'`` mode. Must be finite.
            Default: 0.0.
        invalid_mask (np.ndarray | None): Boolean array, True marks invalid samples to ignore
            (holes, NaNs, saturated pixels). A mask re-weights the output by the valid kernel weight
            so holes are filled rather than darkened; it therefore requires ``order=0`` on every
            filtered axis (a derivative kernel cannot be normalized). It is handled by two separable
            passes (numerator and weights) divided once at the end, so any number of filtered axes
            and per-axis modes are supported (see module docstring).
            Shape: broadcastable to ``data.shape``, dtype: bool.
            Default: None.
        output (np.ndarray | None): Destination to write into, instead of allocating. Must have
            shape ``data.shape`` and the returned dtype (``float32`` for float32 and smaller data,
            ``float64`` otherwise).
            Default: None.
        workers (int | None): Maximum number of threads, forwarded to :func:`edgeless.convolve.convolve`.
            Default: None (all cores).
        chunk_bytes (int): Memory budget of the FFT buffers, forwarded to :func:`edgeless.convolve.convolve`.
            Default: 16 MiB.
        weight_rtol (float | None): For a normalized axis, relative weight below which an output
            is set to NaN, forwarded to :func:`edgeless.convolve.convolve`.
            Default: ``1000 * eps``.

    Returns:
        np.ndarray: Filtered array of shape ``data.shape``, float32 for float32 (and smaller) data,
            float64 otherwise.

    Raises:
        ValueError: If an axis is out of range or repeated, a ``sigma``/``order``/``mode``/``cval``
            sequence does not match ``axes``, ``output`` does not have ``data.shape`` and the returned
            dtype, a ``cval`` is not finite, or ``invalid_mask`` is given with a non-zero ``order`` on
            any filtered axis (a mask needs normalization, undefined for a derivative kernel).

    Examples:
        Border-aware Gaussian blur (the borders are re-weighted, not darkened):

        >>> rng = np.random.default_rng(0)
        >>> image = 1.0 + rng.random((64, 64))
        >>> blurred = gaussian_filter(image, sigma=4.0)
        >>> blurred.shape, bool(blurred.min() > 1.0)
        ((64, 64), True)

        Match ``scipy.ndimage.gaussian_filter`` with its boundary handling (a non-``'ignore'`` mode
        with no mask is a plain convolution, so it equals ndimage):

        >>> import scipy.ndimage as ndi
        >>> out = gaussian_filter(image, sigma=2.0, mode="reflect")
        >>> bool(np.allclose(out, ndi.gaussian_filter(image, sigma=2.0, mode="reflect")))
        True
    """
    data = np.asarray(data)

    count = data.ndim if axes is None else len(axes)
    axes = _resolve_axes(axes, data.ndim, count)
    sigmas = _normalize_sequence(sigma, len(axes), "sigma")
    orders = _normalize_sequence(order, len(axes), "order")
    truncates = _normalize_sequence(truncate, len(axes), "truncate")
    modes: list[PaddingMode | None] = _normalize_sequence(mode, len(axes), "mode")
    cvals = _normalize_sequence(cval, len(axes), "cval")
    invalid_mask = _validate_invalid_mask(invalid_mask, data.shape)

    # Skip (near) identity axes, as in scipy.ndimage.
    keep = [sigma > _SIGMA_EPS for sigma in sigmas]
    axes = tuple(axis for axis, k in zip(axes, keep, strict=True) if k)
    modes = [mode for mode, k in zip(modes, keep, strict=True) if k]
    cvals = [cval for cval, k in zip(cvals, keep, strict=True) if k]
    orders = [order for order, k in zip(orders, keep, strict=True) if k]
    truncates = [truncate for truncate, k in zip(truncates, keep, strict=True) if k]
    sigmas = [sigma for sigma, k in zip(sigmas, keep, strict=True) if k]

    # Resolve modes per axis (see ``mode`` docstring): None picks 'ignore'+normalize for a smoothing axis (order=0)
    # and 'reflect' plain for a derivative (order>0).
    rmodes: list[PaddingMode] = [_resolve_mode(mode, order) for mode, order in zip(modes, orders, strict=True)]

    # A mask only helps a smoothing kernel, through normalization (dividing out the holes), which
    # is undefined for a derivative kernel (it sums to ~0): require order 0 on every filtered axis.
    if invalid_mask is not None and any(order != 0 for order in orders):
        raise ValueError(
            "`invalid_mask` requires order 0 on every filtered axis: a mask only helps through "
            "normalization (dividing out the holes), which is undefined for a derivative kernel "
            "(it sums to ~0)."
        )

    # Build 1D kernels for each filtered axis
    kernels = [
        _gaussian_kernel1d(sigma, order, int(truncate * sigma + 0.5))
        for sigma, order, truncate in zip(sigmas, orders, truncates, strict=True)
    ]

    # Normalize only when the kernel weights vary ('ignore' borders re-weight the output); a
    # plain mode needs no re-weighting since the kernel already sums to 1.
    # If invalid_mask is given, then normalize everywhere
    normalize: bool | list[bool] = True
    if invalid_mask is None:
        normalize = [order == 0 and mode == "ignore" for mode, order in zip(rmodes, orders, strict=True)]

    return separable_convolve(
        data,
        kernels,
        axes=axes,
        mode=rmodes,
        cval=cvals,
        normalize=normalize,
        invalid_mask=invalid_mask,
        output=output,
        workers=workers,
        chunk_bytes=chunk_bytes,
        weight_rtol=weight_rtol,
    )


def uniform_filter(  # noqa: PLR0913
    data: np.ndarray,
    size: int | Sequence[int] = 3,
    *,
    axes: tuple[int, ...] | None = None,
    mode: PaddingMode | Sequence[PaddingMode] = "ignore",
    cval: float | Sequence[float] = 0.0,
    invalid_mask: np.ndarray | None = None,
    output: np.ndarray | None = None,
    workers: int | None = None,
    chunk_bytes: int = 16 * 2**20,
    weight_rtol: float | None = None,
) -> np.ndarray:
    """Separable N-D uniform (box / moving-average) filter: a specialization of :func:`separable_correlate`.

    Computes the same result as ``scipy.ndimage.uniform_filter`` (a ``size``-wide box average per
    axis) for its boundary modes, but through edgeless's :func:`correlate` -- so it inherits the
    parallel block-FFT engine, border normalization and invalid-sample support. It builds each 1-D
    box kernel ``ones(size) / size``, resolves the ``normalize`` default per axis, then delegates to
    :func:`separable_correlate`.

    Separable: the N-D box filter is applied as N 1-D correlations (one per filtered axis) instead
    of a single N-D one. An ``invalid_mask`` keeps the separable cost: the numerator
    ``corr(data * valid, B)`` and the weights ``corr(valid, B)`` are each one 1-D pass per axis,
    divided once at the end (two passes per axis instead of one, see module docstring).

    Kernel centring: ``scipy.ndimage.uniform_filter`` is a correlation at ``origin=0``, so this
    routes through :func:`separable_correlate` (``origin=0``). That reproduces scipy's centring for
    every ``size`` -- including the one-sample shift an even box needs, handled by
    :func:`correlate`'s origin mapping rather than by padding the kernel.

    Default (``mode='ignore'``): normalized -- the border is re-weighted by the kernel weight falling
    inside the array (a box average over the in-bounds samples only) instead of being pulled towards
    0. Pass ``mode='reflect'`` (or any other ndimage mode) for a plain correlation matching
    ``scipy.ndimage.uniform_filter``.

    ``size``, ``mode`` and ``cval`` may be given per axis (a sequence matching ``axes``) or as a
    single value shared by all axes. Axes with ``size == 1`` are skipped (identity).

    Args:
        data (np.ndarray): Input d-dimensional array with any real dtype.
            Shape: (n1, ..., nd), dtype: floating | integer.
        size (int | Sequence[int]): Length of the box along each filtered axis, a single value for
            every axis or a sequence matching ``axes``. Each must be a positive integer; ``size == 1``
            is the identity (that axis is not filtered).
            Default: 3.
        axes (tuple[int, ...] | None): Axes to filter.
            Default: None (all axes).
        mode (PaddingMode | Sequence[PaddingMode]): Boundary handling per axis (see
            :func:`edgeless.convolve.convolve`), a single value or a sequence matching ``axes``. The
            default ``'ignore'`` re-weights the border; pass a plain ndimage mode (e.g. ``'reflect'``)
            to match ``scipy.ndimage.uniform_filter``.
            Default: ``'ignore'``.
        cval (float | Sequence[float]): Value outside the array in ``'constant'`` mode. Must be finite.
            Default: 0.0.
        invalid_mask (np.ndarray | None): Boolean array, True marks invalid samples to ignore
            (holes, NaNs, saturated pixels). A mask re-weights the output by the valid kernel weight
            so holes are filled rather than darkened; it therefore forces ``normalize=True`` on every
            axis. It is handled by two separable passes (numerator and weights) divided once at the
            end, so any number of filtered axes and per-axis modes are supported (see module docstring).
            Shape: broadcastable to ``data.shape``, dtype: bool.
            Default: None.
        output (np.ndarray | None): Destination to write into, instead of allocating. Must have
            shape ``data.shape`` and the returned dtype (``float32`` for float32 and smaller data,
            ``float64`` otherwise).
            Default: None.
        workers (int | None): Maximum number of threads, forwarded to :func:`edgeless.convolve.convolve`.
            Default: None (all cores).
        chunk_bytes (int): Memory budget of the FFT buffers, forwarded to :func:`edgeless.convolve.convolve`.
            Default: 16 MiB.
        weight_rtol (float | None): For a normalized axis, relative weight below which an output
            is set to NaN, forwarded to :func:`edgeless.convolve.convolve`.
            Default: ``1000 * eps``.

    Returns:
        np.ndarray: Filtered array of shape ``data.shape``, float32 for float32 (and smaller) data,
            float64 otherwise.

    Raises:
        ValueError: If an axis is out of range or repeated, a ``size``/``mode``/``cval`` sequence
            does not match ``axes``, a ``size`` is not a positive integer, ``output`` does not have
            ``data.shape`` and the returned dtype, or a ``cval`` is not finite.

    Examples:
        Border-aware box blur (the borders are re-weighted, not darkened):

        >>> rng = np.random.default_rng(0)
        >>> image = 1.0 + rng.random((64, 64))
        >>> blurred = uniform_filter(image, size=5)
        >>> blurred.shape, bool(blurred.min() > 1.0)
        ((64, 64), True)

        Match ``scipy.ndimage.uniform_filter`` with its boundary handling (a non-``'ignore'`` mode
        with no mask is a plain correlation, so it equals ndimage, even for an even ``size``):

        >>> import scipy.ndimage as ndi
        >>> out = uniform_filter(image, size=4, mode="reflect")
        >>> bool(np.allclose(out, ndi.uniform_filter(image, size=4, mode="reflect")))
        True
    """
    data = np.asarray(data)

    count = data.ndim if axes is None else len(axes)
    axes = _resolve_axes(axes, data.ndim, count)
    sizes = _normalize_sequence(size, len(axes), "size")
    modes: list[PaddingMode] = _normalize_sequence(mode, len(axes), "mode")
    cvals = _normalize_sequence(cval, len(axes), "cval")
    invalid_mask = _validate_invalid_mask(invalid_mask, data.shape)

    if any(not isinstance(s, (int, np.integer)) or s < 1 for s in sizes):
        raise ValueError("each `size` must be a positive integer")

    # Skip identity axes (size 1), as in scipy.ndimage.
    keep = [size > 1 for size in sizes]
    axes = tuple(axis for axis, k in zip(axes, keep, strict=True) if k)
    modes = [mode for mode, k in zip(modes, keep, strict=True) if k]
    cvals = [cval for cval, k in zip(cvals, keep, strict=True) if k]
    sizes = [size for size, k in zip(sizes, keep, strict=True) if k]

    kernels = [_uniform_kernel1d(size) for size in sizes]

    # Normalize only where the kernel weights vary ('ignore' borders re-weight the output); a plain
    # mode needs no re-weighting since the box already sums to 1. A mask normalizes everywhere.
    normalize: bool | list[bool] = True
    if invalid_mask is None:
        normalize = [mode == "ignore" for mode in modes]

    # Correlate (origin 0) so an even box is centred exactly as scipy.ndimage.uniform_filter does.
    return separable_correlate(
        data,
        kernels,
        axes=axes,
        mode=modes,
        cval=cvals,
        normalize=normalize,
        invalid_mask=invalid_mask,
        output=output,
        workers=workers,
        chunk_bytes=chunk_bytes,
        weight_rtol=weight_rtol,
    )


def gaussian_laplace(  # noqa: PLR0913
    data: np.ndarray,
    sigma: float | Sequence[float],
    *,
    truncate: float | Sequence[float] = 4.0,
    axes: tuple[int, ...] | None = None,
    mode: PaddingMode | Sequence[PaddingMode | None] | None = "reflect",
    cval: float | Sequence[float] = 0.0,
    separable: bool = True,
    output: np.ndarray | None = None,
    workers: int | None = None,
    chunk_bytes: int = 16 * 2**20,
    weight_rtol: float | None = None,
) -> np.ndarray:
    """N-D Laplacian of Gaussian: the sum over the filtered axes of the order-2 Gaussian derivative.

    Computes the same result as ``scipy.ndimage.gaussian_laplace`` (``sum_i d2/dx_i2`` of the
    Gaussian-smoothed input) for its boundary modes, but through edgeless's :func:`convolve` -- so
    it inherits the parallel block-FFT engine. Two equivalent implementations are available through
    ``separable``:

    * ``separable=True`` (the default): ``d`` separable order-2 Gaussian filters (one derivative
      axis each) summed, i.e. ``d`` calls to :func:`gaussian_filter` (``d ** 2`` 1-D passes). Memory
      stays bounded by ``chunk_bytes`` -- the non-convolved axes are chunked.
    * ``separable=False``: builds the full N-D Laplacian-of-Gaussian kernel (the sum of the
      per-axis outer products) and runs a *single* :func:`convolve`. This transforms the data once
      instead of ``~d`` times, so it is **faster essentially everywhere** -- most in 3-D and with
      large kernels (the FFT cost is flat in kernel size). The trade-off is memory: a single N-D
      convolution cannot chunk its convolved (spatial) axes, so one large volume holds the full
      padded buffer and spectrum at once (batch axes are still chunked). Prefer it unless a single
      array is too large to transform whole.

    The two paths give the same result (to FFT round-off) for a plain boundary mode; ``separable``
    is purely a performance/memory choice there. The border-aware behaviors below (``mode=None`` or
    ``'ignore'``) are only available with ``separable=True``.

    Padding: ``mode`` defaults to a single ``'reflect'`` for every axis (matching
    ``scipy.ndimage.gaussian_laplace``). It accepts a per-axis sequence and ``None``, forwarded to
    :func:`gaussian_filter`: a ``None`` axis resolves to the border-aware default there
    (``'reflect'`` for the derivative axis of each term, ``'ignore'`` + normalize for its smoothing
    axes), so the border is re-weighted rather than darkened. Because that mixes modes per term it
    is inherently separable; ``separable=False`` therefore requires a single *plain* mode and raises
    on ``None``, ``'ignore'``, a non-uniform sequence, or ``'constant'`` with a non-zero ``cval``
    (the single LoG kernel, which sums to ~0, pads a constant border differently from the separable
    path).

    No ``invalid_mask``: a mask only helps through normalization (``conv(data * valid) / conv(valid)``),
    which is undefined for a derivative kernel (it sums to ~0). To Laplace-filter data with holes,
    fill them first with a masked normalized :func:`gaussian_filter`, then take the Laplacian of the
    filled array.

    ``sigma``, ``truncate``, ``mode`` and ``cval`` may be given per axis (a sequence matching
    ``axes``) or as a single value shared by all axes.

    Args:
        data (np.ndarray): Input d-dimensional array with any real dtype.
            Shape: (n1, ..., nd), dtype: floating | integer.
        sigma (float | Sequence[float]): Standard deviation of the Gaussian, as a single value for
            every filtered axis or a sequence matching ``axes``. Each must be large enough for the
            grid to resolve a second-derivative kernel (roughly ``>= 0.5``, see Raises).
        truncate (float | Sequence[float]): Truncate the kernel at this many standard deviations
            (the radius is ``int(truncate * sigma + 0.5)``).
            Default: 4.0.
        axes (tuple[int, ...] | None): Axes to filter (summed over). The Laplacian is taken over
            exactly these axes; the others are left untouched.
            Default: None (all axes).
        mode (PaddingMode | Sequence[PaddingMode | None] | None): Boundary handling per axis (see
            :func:`edgeless.convolve.convolve`). The default ``'reflect'`` matches
            ``scipy.ndimage.gaussian_laplace``; ``None`` resolves to the border-aware default of
            :func:`gaussian_filter` (requires ``separable=True``).
            Default: ``'reflect'``.
        cval (float | Sequence[float]): Value outside the array in ``'constant'`` mode. Must be finite.
            Default: 0.0.
        separable (bool): Pick the implementation. ``True`` (default): ``d`` separable filters,
            memory-bounded. ``False``: one N-D convolution, faster but holds the whole spatial FFT
            at once. See above.
            Default: True.
        output (np.ndarray | None): Destination to write into, instead of allocating. Must have
            shape ``data.shape`` and the returned dtype (``float32`` for float32 and smaller data,
            ``float64`` otherwise). May alias ``data``.
            Default: None.
        workers (int | None): Maximum number of threads, forwarded to :func:`edgeless.convolve.convolve`.
            Default: None (all cores).
        chunk_bytes (int): Memory budget of the FFT buffers, forwarded to :func:`edgeless.convolve.convolve`.
            Default: 16 MiB.
        weight_rtol (float | None): Normalization NaN threshold, forwarded to :func:`gaussian_filter`
            (only used by a border-aware ``'ignore'``/``None`` axis, ``separable=True``).
            Default: ``1000 * eps``.

    Returns:
        np.ndarray: Filtered array of shape ``data.shape``, float32 for float32 (and smaller) data,
            float64 otherwise. With no filtered axis (empty ``axes``) the Laplacian is the empty sum,
            i.e. all zeros.

    Raises:
        ValueError: If an axis is out of range or repeated, a ``sigma``/``truncate``/``mode``/``cval``
            sequence does not match ``axes``, ``output`` does not have ``data.shape`` and the returned
            dtype, a filtered axis has a ``sigma`` too small to form a second-derivative kernel (its
            kernel does not annihilate DC: ``|sum| > 0.1 * sum|.|``, roughly ``sigma < 0.5``), or
            ``separable=False`` is combined with ``mode=None``, ``mode='ignore'``, a non-uniform
            ``mode``/``cval``, or ``mode='constant'`` with a non-zero ``cval``.

    Examples:
        Matches ``scipy.ndimage.gaussian_laplace`` with its boundary handling (a plain mode is a
        standard convolution, so it equals ndimage):

        >>> import numpy as np
        >>> import scipy.ndimage as ndi
        >>> rng = np.random.default_rng(0)
        >>> vol = rng.standard_normal((16, 24, 24))
        >>> out = gaussian_laplace(vol, sigma=2.0, mode="reflect")
        >>> bool(np.allclose(out, ndi.gaussian_laplace(vol, sigma=2.0, mode="reflect")))
        True

        The faster single-convolution path gives the same result (``separable`` is a performance
        choice for a plain mode):

        >>> fast = gaussian_laplace(vol, sigma=2.0, mode="reflect", separable=False)
        >>> bool(np.allclose(fast, out, rtol=1e-6, atol=1e-9))
        True
    """
    data = np.asarray(data)

    count = data.ndim if axes is None else len(axes)
    axes = _resolve_axes(axes, data.ndim, count)
    sigmas = _normalize_sequence(sigma, len(axes), "sigma")
    truncates = _normalize_sequence(truncate, len(axes), "truncate")
    modes: list[PaddingMode | None] = _normalize_sequence(mode, len(axes), "mode")
    cvals = _normalize_sequence(cval, len(axes), "cval")

    dtype = np.result_type(data.dtype, np.float32)
    output = _validate_output(output, data.shape, dtype)

    if not axes:  # the Laplacian over no axis is the empty sum: zeros (scipy returns a copy instead)
        output[:] = 0
        return output

    # Every filtered axis is differentiated (order 2) in its own term, so each order-2 1-D kernel
    # must actually behave like a derivative: annihilate DC (sum ~ 0). Below ~sigma 0.5 the grid
    # under-samples the Gaussian's curvature and the kernel degenerates into a near-scaling (at
    # sigma 0: radius 0 -> a size-1 [-1/sigma**2]). Reject, rather than silently returning garbage
    # as scipy does (it skips sigma<=1e-15 and the term becomes a stray smoothed copy).
    radii = [int(truncate * sigma + 0.5) for sigma, truncate in zip(sigmas, truncates, strict=True)]
    kernel_order_2 = [_gaussian_kernel1d(sigma, 2, radius) for sigma, radius in zip(sigmas, radii, strict=True)]
    for axis, sigma_, kernel in zip(axes, sigmas, kernel_order_2, strict=True):
        leak = abs(kernel.sum()) / np.abs(kernel).sum()
        if leak > _DERIVATIVE_DC_RTOL:
            raise ValueError(
                f"sigma={sigma_:g} is too small on axis {axis} to form a second-derivative kernel "
                f"(DC leakage {leak:.2f} > {_DERIVATIVE_DC_RTOL}): use a larger sigma (>= ~0.5), or drop it."
            )

    if separable:
        # Separable: the sum of d separable order-2 Gaussian filters (d ** 2 1-D passes).
        # gaussian_filter resolves mode=None per term (order-2 axis -> 'reflect', order-0 axes ->
        # 'ignore' + normalize). We accumulate straight into `output`; it may alias `data`, so copy
        # the input first (we are about to zero output), then sum each term's scratch into it.
        if np.may_share_memory(output, data):
            data = data.copy()

        output[:] = 0
        scratch = np.empty(data.shape, dtype)
        for i in range(len(axes)):
            orders = [0] * len(axes)
            orders[i] = 2
            gaussian_filter(
                data,
                sigma=sigmas,
                order=orders,
                truncate=truncates,
                axes=axes,
                mode=modes,
                cval=cvals,
                output=scratch,
                workers=workers,
                chunk_bytes=chunk_bytes,
                weight_rtol=weight_rtol,
            )
            output += scratch
        return output

    # Non-separable: one N-D convolution with the full Laplacian-of-Gaussian kernel -- the sum over
    # axes i of the outer product of the order-2 kernel on axis i with the plain Gaussian on the
    # others. It is symmetric (convolve == correlate, origin 0, no flip) and sums to ~0, hence
    # normalize=False. A single convolution takes one plain mode (see _single_plain_mode).
    mode = _validate_single_mode_and_cval(modes, cvals)

    kernel_order_0 = [_gaussian_kernel1d(sigma_, 0, radius) for sigma_, radius in zip(sigmas, radii, strict=True)]
    kernel = np.zeros(tuple(k.size for k in kernel_order_2))
    for i in range(len(axes)):
        parts = [kernel_order_2[i] if k == i else kernel_order_0[k] for k in range(len(axes))]
        kernel += functools.reduce(np.multiply.outer, parts)

    return convolve(
        data,
        kernel,
        axes=axes,
        mode=mode,
        cval=cvals[0],
        normalize=False,
        output=output,
        workers=workers,
        chunk_bytes=chunk_bytes,
        weight_rtol=weight_rtol,
    )


def gaussian_gradient_magnitude(  # noqa: PLR0913
    data: np.ndarray,
    sigma: float | Sequence[float],
    *,
    truncate: float | Sequence[float] = 4.0,
    axes: tuple[int, ...] | None = None,
    mode: PaddingMode | Sequence[PaddingMode | None] | None = "reflect",
    cval: float | Sequence[float] = 0.0,
    output: np.ndarray | None = None,
    workers: int | None = None,
    chunk_bytes: int = 16 * 2**20,
    weight_rtol: float | None = None,
) -> np.ndarray:
    """N-D gradient magnitude of a Gaussian: ``sqrt(sum_i (d/dx_i)^2)`` of the Gaussian-smoothed input.

    Computes the same result as ``scipy.ndimage.gaussian_gradient_magnitude`` for its boundary modes,
    but through edgeless's :func:`convolve` -- so it inherits the parallel block-FFT engine. For each
    filtered axis it takes the order-1 Gaussian derivative (order-0 smoothing on the other axes),
    squares it, sums the squares over the filtered axes, then takes the square root.

    A separable Gaussian-based filter: it is the sum of ``d`` separable order-1 Gaussian filters
    (one derivative axis each, ``d ** 2`` 1-D passes through :func:`gaussian_filter`), each squared
    and accumulated, then rooted. Memory stays bounded by ``chunk_bytes``: the per-term scratch and
    the accumulator are the only extra full-size buffers, and ``output`` is written once at the end,
    so it **may alias** ``data``.

    Padding: ``mode`` defaults to a single ``'reflect'`` for every axis (matching
    ``scipy.ndimage.gaussian_gradient_magnitude``). It accepts a per-axis sequence and ``None``,
    forwarded to :func:`gaussian_filter`: a ``None`` axis resolves to the border-aware default there
    (``'reflect'`` for the derivative axis of each term, ``'ignore'`` + normalize for its smoothing
    axes), so the border is re-weighted rather than darkened.

    No ``invalid_mask``: a mask only helps through normalization (``conv(data * valid) / conv(valid)``),
    which is undefined for a derivative kernel (an order-1 kernel sums to ~0). To gradient-filter data
    with holes, fill them first with a masked normalized :func:`gaussian_filter`, then take the
    gradient magnitude of the filled array.

    ``sigma``, ``truncate``, ``mode`` and ``cval`` may be given per axis (a sequence matching
    ``axes``) or as a single value shared by all axes.

    Args:
        data (np.ndarray): Input d-dimensional array with any real dtype.
            Shape: (n1, ..., nd), dtype: floating | integer.
        sigma (float | Sequence[float]): Standard deviation of the Gaussian, as a single value for
            every filtered axis or a sequence matching ``axes``. Each must be large enough for the
            grid to resolve a first-derivative kernel (radius ``int(truncate * sigma + 0.5) >= 1``,
            roughly ``>= 0.5 / truncate``; see Raises).
        truncate (float | Sequence[float]): Truncate the kernel at this many standard deviations
            (the radius is ``int(truncate * sigma + 0.5)``).
            Default: 4.0.
        axes (tuple[int, ...] | None): Axes to filter (take the gradient over). The gradient magnitude
            is taken over exactly these axes; the others are left untouched (batch axes). This matches
            ``scipy.ndimage.gaussian_gradient_magnitude`` when filtering every axis (``axes=None``);
            for an axes subset edgeless leaves the other axes alone (scipy instead smooths them).
            Default: None (all axes).
        mode (PaddingMode | Sequence[PaddingMode | None] | None): Boundary handling per axis (see
            :func:`edgeless.convolve.convolve`). The default ``'reflect'`` matches
            ``scipy.ndimage.gaussian_gradient_magnitude``; ``None`` resolves to the border-aware
            default of :func:`gaussian_filter`.
            Default: ``'reflect'``.
        cval (float | Sequence[float]): Value outside the array in ``'constant'`` mode. Must be finite.
            Default: 0.0.
        output (np.ndarray | None): Destination to write into, instead of allocating. Must have
            shape ``data.shape`` and the returned dtype (``float32`` for float32 and smaller data,
            ``float64`` otherwise). May alias ``data``.
            Default: None.
        workers (int | None): Maximum number of threads, forwarded to :func:`edgeless.convolve.convolve`.
            Default: None (all cores).
        chunk_bytes (int): Memory budget of the FFT buffers, forwarded to :func:`edgeless.convolve.convolve`.
            Default: 16 MiB.
        weight_rtol (float | None): Normalization NaN threshold, forwarded to :func:`gaussian_filter`
            (only used by a border-aware ``'ignore'``/``None`` axis).
            Default: ``1000 * eps``.

    Returns:
        np.ndarray: Filtered array of shape ``data.shape``, float32 for float32 (and smaller) data,
            float64 otherwise. With no filtered axis (empty ``axes``) the gradient is empty, so the
            magnitude is all zeros (scipy returns a copy of the input instead).

    Raises:
        ValueError: If an axis is out of range or repeated, a ``sigma``/``truncate``/``mode``/``cval``
            sequence does not match ``axes``, ``output`` does not have ``data.shape`` and the returned
            dtype, or a filtered axis has a ``sigma`` too small to form a first-derivative kernel (its
            radius ``int(truncate * sigma + 0.5)`` collapses to 0, roughly ``sigma < 0.5 / truncate``
            -- a single ``[0]`` kernel that would silently drop that axis).

    Examples:
        Matches ``scipy.ndimage.gaussian_gradient_magnitude`` with its boundary handling (a plain mode
        is a standard convolution per term, so it equals ndimage):

        >>> import numpy as np
        >>> import scipy.ndimage as ndi
        >>> rng = np.random.default_rng(0)
        >>> image = rng.standard_normal((40, 50))
        >>> out = gaussian_gradient_magnitude(image, sigma=2.0, mode="reflect")
        >>> ref = ndi.gaussian_gradient_magnitude(image, sigma=2.0, mode="reflect")
        >>> bool(np.allclose(out, ref, rtol=1e-6, atol=1e-9))
        True

        The gradient magnitude is non-negative everywhere:

        >>> bool(out.min() >= 0.0)
        True
    """
    data = np.asarray(data)

    count = data.ndim if axes is None else len(axes)
    axes = _resolve_axes(axes, data.ndim, count)
    sigmas = _normalize_sequence(sigma, len(axes), "sigma")
    truncates = _normalize_sequence(truncate, len(axes), "truncate")
    modes: list[PaddingMode | None] = _normalize_sequence(mode, len(axes), "mode")
    cvals = _normalize_sequence(cval, len(axes), "cval")

    dtype = np.result_type(data.dtype, np.float32)
    output = _validate_output(output, data.shape, dtype)

    if not axes:  # no filtered axis: the gradient is empty, so its magnitude is 0 (scipy returns a copy)
        output[:] = 0
        return output

    # Every filtered axis is differentiated (order 1). An order-1 Gaussian kernel is antisymmetric, so
    # it annihilates DC for *any* resolvable radius -> unlike the order-2 kernel in gaussian_laplace,
    # there is no DC-leakage to test. It only degenerates when the radius collapses to 0: the kernel
    # becomes a single [0], the derivative term vanishes and that axis is silently dropped (scipy turns
    # it into a stray smoothed copy). Reject a sigma too small to form a first-derivative kernel.
    for axis, sigma_, truncate_ in zip(axes, sigmas, truncates, strict=True):
        if int(truncate_ * sigma_ + 0.5) < 1:
            raise ValueError(
                f"sigma={sigma_:g} is too small on axis {axis} to form a first-derivative kernel "
                f"(radius 0): use a larger sigma/truncate, or drop it."
            )

    # Sum of d separable order-1 Gaussian filters, squared, then rooted (d ** 2 1-D passes).
    # gaussian_filter resolves mode=None per term (order-1 axis -> 'reflect', order-0 axes ->
    # 'ignore' + normalize). We accumulate straight into `output`; it may alias `data`, so copy the
    # input first (we are about to zero output), then add each term's squared scratch into it.
    if np.may_share_memory(output, data):
        data = data.copy()

    output[:] = 0
    scratch = np.empty(data.shape, dtype)
    for i in range(len(axes)):
        orders = [0] * len(axes)
        orders[i] = 1
        gaussian_filter(
            data,
            sigma=sigmas,
            order=orders,
            truncate=truncates,
            axes=axes,
            mode=modes,
            cval=cvals,
            output=scratch,
            workers=workers,
            chunk_bytes=chunk_bytes,
            weight_rtol=weight_rtol,
        )
        scratch *= scratch  # square in place
        output += scratch
    np.sqrt(output, out=output)
    return output


def _validate_single_mode_and_cval(modes: list[PaddingMode | None], cvals: list[float]) -> PaddingMode:
    """The single plain boundary mode (and cval) the non-separable Laplacian path needs, or raise.

    A single N-D convolution applies one mode uniformly, so per-axis ``mode``/``cval`` are rejected,
    as are ``None`` and ``'ignore'`` (the border-aware / per-term resolutions only the separable
    path can reproduce) and ``'constant'`` with a non-zero ``cval`` (the LoG kernel sums to ~0, so a
    constant border is padded differently from the separable path). Assumes a non-empty filter.
    """
    if len(set(cvals)) > 1:
        raise ValueError(f"`separable=False` needs one cval for all axes, got {cvals}; use separable=True.")

    if len(set(modes)) > 1:
        raise ValueError(f"`separable=False` needs one boundary mode for all axes, got {modes}; use separable=True.")

    mode = modes[0]
    if mode is None:
        raise ValueError(
            "`separable=False` needs an explicit single boundary mode, got mode=None (None selects the "
            "border-aware per-axis default, which only the separable path can reproduce): pass a plain "
            "mode like 'reflect', or use separable=True."
        )
    mode = _validate_mode(mode)
    if mode == "ignore":
        raise ValueError(
            "`separable=False` cannot use mode='ignore' (its normalized border re-weighting is only "
            "available in the separable path): pass a plain mode like 'reflect', or use separable=True."
        )
    if mode == "constant" and cvals[0] != 0.0:
        raise ValueError(
            "`separable=False` does not support mode='constant' with a non-zero cval: the single "
            "Laplacian-of-Gaussian kernel pads the border differently from the separable path; use "
            "separable=True, or cval=0."
        )
    return mode
