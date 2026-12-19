"""Separable N-D Gaussian filter, built on :func:`edgeless.convolve.convolve`.

Provides the public :func:`gaussian_filter` function. See its own docstring for a more
complete documentation.

Like ``scipy.ndimage.gaussian_filter``, the N-D Gaussian is a sequence of 1-D convolutions, one
per active axis, each running through :func:`edgeless.convolve.convolve` -- so the filter inherits
edgeless's boundary handling and its block-FFT engine.

Separability and normalization: with ``mode='ignore'`` and no invalid samples, applying the 1-D
normalized convolution axis by axis gives *exactly* the N-D normalized convolution with the
separable Gaussian kernel -- the validity region is the full rectangle, which is separable, so the
per-axis weight sums multiply to the N-D weight sum. An ``invalid_mask`` makes the *ratio*
non-separable, but its numerator ``conv(data * valid, G)`` and its weights ``conv(valid, G)`` are
each a plain (un-normalized) convolution with the separable kernel ``G`` -- so each is still one
1-D pass per axis, and the single division happens once at the end (see
:func:`_gaussian_filter_masked`). This stays exact for any number of filtered axes and for per-axis
modes, with no N-D fallback.

Memory: the no-mask path allocates a single working buffer (the ``output`` array): the first pass
reads the input and writes it; every later pass convolves that buffer in place (``convolve``
supports an aliased ``output``), so it never allocates a full-size array per axis. A mask adds one
more full-size buffer, the weights ``conv(valid, G)``, convolved in step with the data.

The 1-D kernel is built by :func:`_gaussian_kernel1d`, copied from ``scipy.ndimage._filters``.
"""

from __future__ import annotations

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
    cval: float | Sequence[float] = 0.0,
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
    of a single N-D convolution. An ``invalid_mask`` keeps the separable cost: the numerator
    ``conv(data * valid, G)`` and the weights ``conv(valid, G)`` are each one 1-D pass per axis,
    divided once at the end (two passes per axis instead of one, see module docstring).

    Per-axis defaults (``mode=None``): a smoothing axis (``order=0``) uses ``mode='ignore'`` and is
    normalized -- the border is re-weighted by the kernel weight falling inside the array instead of
    being pulled towards 0.
    A derivative axis (``order >= 1``) falls back to ndimage's``mode='reflect'`` as a standard
    convolution. Pass ``mode='constant'`` (with the default ``cval=0``) for a true zero-padded Gaussian.

    ``sigma``, ``order``, ``mode`` and ``cval`` may be given per axis (a sequence matching ``axes``)
    or as a single value shared by all axes. Axes with ``sigma <= 1e-15`` are skipped (identity).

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
    dtype = np.result_type(data.dtype, np.float32)

    axes = _resolve_axes(axes, data.ndim)
    sigmas = _normalize_sequence(sigma, len(axes), "sigma")
    orders = _normalize_sequence(order, len(axes), "order")
    modes: list[PaddingMode | None] = _normalize_sequence(mode, len(axes), "mode")
    cvals = _normalize_sequence(cval, len(axes), "cval")

    invalid_mask = _validate_invalid_mask(invalid_mask, data.shape)
    output = _validate_output(output, data.shape, dtype)

    # Resolve mode per axis (see the ``mode`` docstring): None picks 'ignore' for a
    # smoothing axis (order=0) and 'reflect' for a derivative (order>0)
    active: list[tuple[int, float, int, PaddingMode, float]] = []  # axis, sigma, order, mode, cval
    for axis, sigma_, order_, mode_, cval_ in zip(axes, sigmas, orders, modes, cvals, strict=True):
        if sigma_ <= _SIGMA_EPS:  # (near) identity: skipped, as in scipy.ndimage
            continue
        rmode = _resolve_mode(mode_, order_)
        active.append((axis, sigma_, order_, rmode, cval_))

    # A mask only makes sense for smoothing kernel via normalization. (Requires order=0 on every filtered axis.)
    if invalid_mask is not None and any(order_ != 0 for _, _, order_, _, _ in active):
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

    if invalid_mask is not None:  # the ratio is not separable, but its numerator and weights are
        return _gaussian_filter_masked(
            data,
            invalid_mask,
            active,
            truncate=truncate,
            output=output,
            workers=workers,
            chunk_bytes=chunk_bytes,
            weight_rtol=weight_rtol,
        )

    # Separable fast path (no mask): one 1-D convolution per active axis.
    src = data
    for axis, sigma_, order_, mode_, cval_ in active:
        radius = int(truncate * sigma_ + 0.5)
        kernel = _gaussian_kernel1d(sigma_, order_, radius)
        convolve(
            src,
            kernel,
            axes=(axis,),
            mode=mode_,
            cval=cval_,
            # Normalize only when the kernel weights vary ('ignore' borders re-weight the output);
            # the kernel already sums to 1, so a plain mode needs no re-weighting.
            normalize=order_ == 0 and mode_ == "ignore",
            output=output,
            workers=workers,
            chunk_bytes=chunk_bytes,
            weight_rtol=weight_rtol,
        )
        src = output

    return output


def _gaussian_filter_masked(
    data: np.ndarray,
    invalid_mask: np.ndarray,
    active: list[tuple[int, float, int, PaddingMode, float]],  # axis, sigma, order (0), mode, cval
    *,
    truncate: float,
    output: np.ndarray,
    workers: int | None,
    chunk_bytes: int,
    weight_rtol: float | None,
) -> np.ndarray:
    """Exact masked Gaussian: ``conv(data * valid, G) / conv(valid, G)``, both separable.

    The ratio is not separable (there is no per-axis normalization), but the numerator and the
    weights are each a plain convolution with the separable kernel ``G``, so each is one 1-D pass
    per axis; the division happens once at the end. With a single mode this reproduces the N-D
    normalized convolution with the outer-product Gaussian exactly, because every 1-D kernel sums
    to 1 (order 0, enforced by the caller) -- which also makes constant-``cval`` padding axis by
    axis equal to padding the N-D array with ``cval``.

    Per-axis modes and cvals are allowed: outside the array the validity map is 0 for ``'ignore'``,
    1 for ``'constant'`` (the outside is ``cval``, valid data) and follows the mode otherwise -- the
    same outside weight :func:`edgeless._precompute._border_corrections` adds to an N-D mask convolution.
    """
    dtype = output.dtype
    weights = (~invalid_mask).astype(dtype)  # validity map -> conv(valid, G)
    output[...] = data
    np.copyto(output, 0, where=invalid_mask)  # data * valid (NaNs under the mask are fine)

    for axis, sigma, _, mode, cval in active:
        kernel = _gaussian_kernel1d(sigma, 0, int(truncate * sigma + 0.5))
        # The weights use the same mode as the data, differing only in the outside value: in
        # 'constant' mode the outside is valid (cval=1, a kernel summing to 1 adds its full outside
        # weight); 'ignore' leaves it 0 (invalid), the extension modes carry the inside validity out.
        weights_cval = 1.0 if mode == "constant" else 0.0
        convolve(
            output,
            kernel,
            axes=(axis,),
            mode=mode,
            cval=cval,
            output=output,
            workers=workers,
            chunk_bytes=chunk_bytes,
        )
        convolve(
            weights,
            kernel,
            axes=(axis,),
            mode=mode,
            cval=weights_cval,
            output=weights,
            workers=workers,
            chunk_bytes=chunk_bytes,
        )

    # No valid sample under the kernel -> NaN. The outer-product kernel sums to 1, so the threshold
    # matches convolve's default (weight_rtol * sum(|kernel|)); weights are >= 0, so no abs() needed.
    threshold = 1000 * np.finfo(dtype).eps if weight_rtol is None else weight_rtol
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(output, weights, out=output)
    np.copyto(output, np.nan, where=weights <= threshold)
    return output
