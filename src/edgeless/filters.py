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

This module is expected to grow with further filters.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from edgeless._validation import _validate_invalid_mask
from edgeless.separable import _normalize_sequence, _resolve_axes, separable_convolve, separable_correlate

if TYPE_CHECKING:
    from collections.abc import Sequence

    from edgeless._modes import PaddingMode

# Axes whose sigma is below this are treated as identity and skipped, as in scipy.ndimage.
_SIGMA_EPS = 1e-15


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
