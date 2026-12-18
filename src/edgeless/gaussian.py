"""Separable N-D Gaussian filter, built on :func:`edgeless.convolve.convolve`.

Provides the public :func:`gaussian_filter` function. See its own docstring for a more
complete documentation.

Like ``scipy.ndimage.gaussian_filter``, the N-D Gaussian is a sequence of 1-D convolutions, one
per active axis, each running through :func:`edgeless.convolve.convolve` -- so the filter inherits
edgeless's boundary handling and its block-FFT engine.

Separability and normalization: with ``mode='ignore'`` and no invalid samples, applying the 1-D
normalized convolution axis by axis gives *exactly* the N-D normalized convolution with the
separable Gaussian kernel -- the validity region is the full rectangle, which is separable, so the
per-axis weight sums multiply to the N-D weight sum. An ``invalid_mask`` is *not* separable, so
with more than one filtered axis :func:`gaussian_filter` falls back to one exact N-D convolution
(the outer product of the 1-D kernels, one :func:`convolve` call) and warns; a single filtered
axis stays on the separable fast path.

Memory: a single working buffer (the ``output`` array) is allocated. The first pass reads the
input and writes it; every later pass convolves that buffer in place (``convolve`` supports an
aliased ``output``), so the filter never allocates a full-size array per axis.

The 1-D kernel is built by :func:`_gaussian_kernel1d`, copied from ``scipy.ndimage._filters``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from edgeless._validation import _validate_invalid_mask, _validate_output
from edgeless.convolve import convolve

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


def _resolve_axes(axes: tuple[int, ...] | None, ndim: int) -> tuple[int, ...]:
    """All axes if ``None``; otherwise normalize negatives and check they are in range and unique."""
    if axes is None:
        return tuple(range(ndim))

    resolved = []
    for axis in axes:
        if not -ndim <= axis < ndim:
            raise ValueError(f"axis {axis} is out of bounds for an array of dimension {ndim}")
        resolved.append(axis % ndim)

    if len(set(resolved)) != len(resolved):
        raise ValueError("`axes` must be unique")
    return tuple(resolved)


def _resolve_mode(mode: PaddingMode | None, order: int) -> PaddingMode:
    """The per-axis default for ``mode=None``: 'ignore' to smooth (order 0), 'reflect' to differentiate."""
    if mode is not None:
        return mode
    return "ignore" if order == 0 else "reflect"


T = TypeVar("T")


def _normalize_sequence(value: T | Sequence[T], count: int, name: str) -> list[T]:
    """Broadcast a scalar to ``count`` copies, or pass through a sequence of exactly that length.

    A ``str`` (e.g. ``mode``) counts as a scalar, not a sequence of characters.
    """
    if not isinstance(value, str) and isinstance(value, Iterable):
        values = list(value)
        if len(values) != count:
            raise ValueError(f"`{name}` must be a scalar or a sequence of length {count}, got length {len(values)}")
        return values
    return [value] * count


def gaussian_filter(  # noqa: PLR0913
    data: np.ndarray,
    sigma: float | Sequence[float],
    *,
    order: int | Sequence[int] = 0,
    truncate: float = 4.0,
    axes: tuple[int, ...] | None = None,
    mode: PaddingMode | Sequence[PaddingMode | None] | None = None,
    cval: float = 0.0,
    invalid_mask: np.ndarray | None = None,
    output: np.ndarray | None = None,
    workers: int | None = None,
    chunk_bytes: int = 16 * 2**20,
    weight_rtol: float | None = None,
) -> np.ndarray:
    """Separable N-D Gaussian filter: one 1-D :func:`edgeless.convolve.convolve` per axis.

    Computes the same result as ``scipy.ndimage.gaussian_filter`` (same 1-D kernels, same kernel
    size ``2 * round(truncate * sigma) + 1`` per axis) for its boundary modes, but through
    edgeless's :func:`convolve` -- so it inherits the parallel block-FFT engine, border
    normalization and invalid-sample support.

    Separable: the N-D Gaussian is applied as N 1-D convolutions (one per filtered axis) instead
    of a single N-D convolution. The one exception is an ``invalid_mask`` spanning more than one
    filtered axis, which is not separable and falls back to a single exact (slower) normalized N-D
    convolution (and warns).

    Per-axis defaults (``mode=None``): a smoothing axis (``order=0``) uses ``mode='ignore'`` and is
    normalized -- the border is re-weighted by the kernel weight falling inside the array instead of
    being pulled towards 0.
    A derivative axis (``order >= 1``) falls back to ndimage's``mode='reflect'`` as a standard
    convolution. Pass ``mode='constant'`` (with the default ``cval=0``) for a true zero-padded Gaussian.

    ``sigma``, ``order`` and ``mode`` may be given per axis (a sequence matching ``axes``) or as a
    single value shared by all axes. Axes with ``sigma <= 1e-15`` are skipped (identity).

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
        truncate (float): Truncate the kernel at this many standard deviations; the radius is
            ``int(truncate * sigma + 0.5)``.
            Default: 4.0.
        axes (tuple[int, ...] | None): Axes to filter.
            Default: None (all axes).
        mode (PaddingMode | Sequence[PaddingMode | None] | None): Boundary handling per axis (see
            :func:`edgeless.convolve.convolve`). ``None`` (the default) resolves per axis from
            ``order``: ``'ignore'`` for a smoothing axis (``order=0``, border re-weighting) and
            ``'reflect'`` for a derivative axis (``order>=1``, matching ``scipy.ndimage``).
            Default: ``None``.
        cval (float): Value outside the array in ``'constant'`` mode. Must be finite.
            Default: 0.0.
        invalid_mask (np.ndarray | None): Boolean array, True marks invalid samples to ignore
            (holes, NaNs, saturated pixels), forwarded to :func:`edgeless.convolve.convolve`. A mask
            forces normalization on every (smoothing) axis, so holes are re-weighted rather than
            darkened; it therefore requires ``order=0`` on every filtered axis (a derivative kernel
            cannot be normalized). Since a mask is not separable, giving one switches to a single
            exact N-D convolution (slower, see module docstring) and warns.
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
        ValueError: If an axis is out of range or repeated, a ``sigma``/``order``/``mode`` sequence
            does not match ``axes``, ``output`` does not have ``data.shape`` and the returned dtype,
            ``cval`` is not finite, ``invalid_mask`` is given with a non-zero ``order`` on any
            filtered axis (a mask needs normalization, undefined for a derivative kernel), or
            ``invalid_mask`` is given with more than one filtered axis and the resolved per-axis modes
            differ (the exact N-D fallback convolves all axes at once, so it needs a single mode).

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
    dtype = np.result_type(data.dtype, np.float32)

    axes = _resolve_axes(axes, data.ndim)
    sigmas = _normalize_sequence(sigma, len(axes), "sigma")
    orders = _normalize_sequence(order, len(axes), "order")
    modes: list[PaddingMode | None] = _normalize_sequence(mode, len(axes), "mode")

    invalid_mask = _validate_invalid_mask(invalid_mask, data.shape)
    output = _validate_output(output, data.shape, dtype)

    # Resolve mode per axis (see the ``mode`` docstring): None picks 'ignore' for a
    # smoothing axis (order=0) and 'reflect' for a derivative (order>0)
    active: list[tuple[int, float, int, PaddingMode]] = []  # axis, sigma, order, mode
    for axis, sigma_, order_, mode_ in zip(axes, sigmas, orders, modes, strict=True):
        if sigma_ <= _SIGMA_EPS:  # (near) identity: skipped, as in scipy.ndimage
            continue
        rmode = _resolve_mode(mode_, order_)
        active.append((axis, sigma_, order_, rmode))

    # A mask only makes sense for smoothing kernel via normalization. (Requires order=0 on every filtered axis.)
    if invalid_mask is not None and any(order_ != 0 for _, _, order_, _ in active):
        raise ValueError(
            "`invalid_mask` requires order 0 on every filtered axis: a mask only helps through "
            "normalization (dividing out the holes), which is undefined for a derivative kernel "
            "(it sums to ~0)."
        )

    if not active:  # every axis is (near) identity: copy the input, honoring the mask
        output[...] = data
        if invalid_mask is not None:  # an identity filter cannot fill a hole: leave it invalid (NaN)
            np.copyto(output, np.nan, where=invalid_mask)
        return output

    if invalid_mask is not None and len(active) > 1:
        # XXX: could be me done by computing the weight via separable conv?
        return _gaussian_filter_nd(
            data,
            invalid_mask,
            active,
            truncate=truncate,
            cval=cval,
            output=output,
            workers=workers,
            chunk_bytes=chunk_bytes,
            weight_rtol=weight_rtol,
        )

    # Separable fast path: one 1-D convolution per active axis.
    src = data
    for axis, sigma_, order_, mode_ in active:
        radius = int(truncate * sigma_ + 0.5)
        kernel = _gaussian_kernel1d(sigma_, order_, radius)
        convolve(
            src,
            kernel,
            axes=(axis,),
            mode=mode_,
            cval=cval,
            # Normalize only when kernel weights vary ('ignore' borders or a mask);
            # the kernel already sums to 1, so a plain mode with no mask needs no re-weighting.
            normalize=order_ == 0 and (mode_ == "ignore" or invalid_mask is not None),
            invalid_mask=invalid_mask,
            output=output,
            workers=workers,
            chunk_bytes=chunk_bytes,
            weight_rtol=weight_rtol,
        )
        src = output

    return output


def _gaussian_filter_nd(  # noqa: PLR0913
    data: np.ndarray,
    invalid_mask: np.ndarray,
    active: list[tuple[int, float, int, PaddingMode]],  # axis, sigma, order, mode
    *,
    truncate: float,
    cval: float,
    output: np.ndarray,
    workers: int | None,
    chunk_bytes: int,
    weight_rtol: float | None,
) -> np.ndarray:
    """Exact masked Gaussian: one N-D convolution with the outer product of the 1-D kernels.

    A mask is not separable, so the per-axis passes cannot reproduce the N-D normalized Gaussian;
    this falls back to a single (slower) N-D ``convolve`` and warns.

    Note: ``convolve`` applies one ``mode`` to every convolved axis, so the resolved per-axis modes must be uniform.
          Masking only makes sense with normalization and smoothing kernel (caller already checked order is 0).
    """
    modes = {mode for _, _, _, mode in active}
    if len(modes) > 1:
        raise ValueError(
            "`invalid_mask` with more than one filtered axis needs a single `mode` "
            f"(the exact N-D fallback convolves all axes at once), got {sorted(modes)}"
        )

    warnings.warn(
        "`invalid_mask` with more than one filtered axis: gaussian_filter falls back to a single "
        "N-D convolution (slower) to stay exact, as a separable pass cannot honor a mask across axes.",
        stacklevel=3,
    )

    nd_kernel = _gaussian_kernel1d(active[0][1], active[0][2], int(truncate * active[0][1] + 0.5))
    for _, sigma, order, _ in active[1:]:
        nd_kernel = np.multiply.outer(nd_kernel, _gaussian_kernel1d(sigma, order, int(truncate * sigma + 0.5)))

    convolve(
        data,
        nd_kernel,
        axes=tuple(axis for axis, _, _, _ in active),
        mode=next(iter(modes)),
        cval=cval,
        normalize=True,  # a mask requires order 0 on every axis (checked by the caller) -> normalized
        invalid_mask=invalid_mask,
        output=output,
        workers=workers,
        chunk_bytes=chunk_bytes,
        weight_rtol=weight_rtol,
    )
    return output
