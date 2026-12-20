"""Separable N-D filtering, built on :func:`edgeless.convolve.convolve`.

Provides the public :func:`separable_convolve` (a sequence of 1-D convolutions, one per axis) and
two specializations of it, :func:`gaussian_filter` (a Gaussian filter) and :func:`uniform_filter` (a
box / moving-average filter). See their own docstrings for a more complete documentation.

A separable N-D filter is a sequence of 1-D convolutions, one per filtered axis, each running
through :func:`edgeless.convolve.convolve` -- so it inherits edgeless's boundary handling and its
block-FFT engine, at a fraction of the cost of the equivalent N-D convolution with the
outer-product kernel.

Separability and normalization: with ``mode='ignore'`` and no invalid samples, applying the 1-D
normalized convolution axis by axis gives *exactly* the N-D normalized convolution with the
separable (outer-product) kernel -- the validity region is the full rectangle, which is separable,
so the per-axis weight sums multiply to the N-D weight sum. An ``invalid_mask`` makes that *ratio*
non-separable, but its numerator ``conv(data * valid, G)`` and its weights ``conv(valid, G)`` are
each a plain (un-normalized) convolution with the separable kernel ``G`` -- so each is still one
1-D pass per axis, and the single division happens once at the end (see
:func:`_separable_normalized_masked`). This stays exact for any number of filtered axes and for
per-axis modes. Because that single division is the whole normalization, ``normalize`` must be the
same on every axis with a mask (all True -> the divided result, all False -> the biased result that
:func:`convolve` itself produces); a per-axis normalization would not be separable.

Memory: the default path allocates a single working buffer (the ``output`` array): the first pass
reads the input and writes it; every later pass convolves that buffer in place (``convolve``
supports an aliased ``output``), so it never allocates a full-size array per axis. A normalized mask
adds one more full-size buffer, the weights ``conv(valid, G)``, convolved in step with the data.

:func:`gaussian_filter` and :func:`uniform_filter` are thin specializations: each builds its per-axis
1-D kernels (via :func:`_gaussian_kernel1d`, vendored from ``scipy.ndimage._filters``, or
:func:`_uniform_kernel1d`, the box kernel) and picks the per-axis ``mode``/``normalize`` defaults,
then delegates to :func:`separable_convolve`.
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


def _uniform_kernel1d(size: int) -> np.ndarray:
    """1-D box (moving-average) kernel ``ones(size) / size``.

    Fed to :func:`separable_correlate` (``origin=0``), which centres it exactly like
    ``scipy.ndimage.uniform_filter`` -- including the one-sample shift an even box needs, handled by
    :func:`edgeless.convolve.correlate`'s origin mapping rather than here.
    """
    if size < 1:
        raise ValueError("`size` must be a positive integer")
    return np.full(size, 1.0 / size)


def _resolve_axes(axes: tuple[int, ...] | None, ndim: int, count: int) -> tuple[int, ...]:
    """The ``count`` axes to filter: default to the last ``count`` (like convolve), else normalize & check.

    ``axes=None`` picks the trailing ``count`` axes ``(-count, ..., -1)`` -- so ``count == ndim``
    (every kernel/sigma given, no explicit ``axes``) means every axis. An explicit ``axes`` must have
    exactly ``count`` entries (one per kernel), with the data axis ``axes[i]`` matching kernel ``i``.
    """
    if axes is None:
        if count > ndim:
            raise ValueError(f"got {count} kernels but data has only {ndim} dimension(s); pass `axes`")
        return tuple(range(ndim - count, ndim))

    if len(axes) != count:
        raise ValueError(f"`axes` must have length {count}, got {len(axes)}")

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


def separable_convolve(  # noqa: PLR0913
    data: np.ndarray,
    kernels: Sequence[np.ndarray],
    *,
    axes: tuple[int, ...] | None = None,
    mode: PaddingMode | Sequence[PaddingMode] = "ignore",
    cval: float | Sequence[float] = 0.0,
    normalize: bool | Sequence[bool] = False,
    invalid_mask: np.ndarray | None = None,
    origin: int | Sequence[int] = 0,
    output: np.ndarray | None = None,
    workers: int | None = None,
    chunk_bytes: int = 16 * 2**20,
    weight_rtol: float | None = None,
) -> np.ndarray:
    """Separable N-D convolution: one 1-D :func:`edgeless.convolve.convolve` per axis.

    Convolves ``data`` with the separable (outer-product) kernel ``kernels[0] (x) kernels[1] ...``
    by applying each 1-D kernel along its axis in turn, reusing a single buffer -- so it matches the
    N-D convolution with that outer-product kernel but at a fraction of the cost (and memory). It is
    the engine behind :func:`gaussian_filter`, and the building block for any separable filter
    (uniform/box, or a user-designed one).

    ``mode``, ``cval`` and ``normalize`` may be given per axis (a sequence matching ``kernels``) or
    as a single value shared by every axis. Each 1-D pass is a full :func:`convolve`, so it inherits
    all of ``convolve``'s boundary handling, normalization and invalid-sample semantics; see that
    function for the meaning of each option.

    Normalization is per axis: with ``mode='ignore'`` and ``normalize=True`` on every axis (and no
    mask), the result is *exactly* the N-D normalized convolution with the separable kernel (border
    re-weighting), because the validity region is the separable full rectangle.

    Invalid samples (``invalid_mask``) are handled separably too, but normalization must then be the
    same on every axis (the division is global, not per axis):

    * ``normalize=False`` on every axis (the default): exactly :func:`convolve`'s behavior with a
      mask and no normalization -- invalid samples are set to 0 and the result is *not* divided, so
      holes bias it towards 0 (``convolve`` warns about this). The mask is applied once, on the
      first pass.
    * ``normalize=True`` on every axis: the exact masked normalized convolution,
      ``conv(data * valid, G) / conv(valid, G)``, computed as ``2 * len(kernels)`` plain 1-D passes
      (numerator and weights) divided once at the end. Outputs with no valid sample under the kernel
      become NaN (see ``weight_rtol``). Per-axis ``mode``/``cval`` are honored.
    * A *mixed* ``normalize`` with a mask raises: a single-axis normalization is not separable.

    Warning:
        ``normalize=True`` on an axis divides by that axis's kernel-weight sum, which is only
        well-behaved for non-negative kernels. The caller is responsible for pairing ``normalize``
        with a suitable kernel: :func:`convolve` raises if a normalized kernel sums to ~0 (a
        derivative) and warns if it has negative weights.

    Args:
        data (np.ndarray): Input d-dimensional array with any real dtype.
            Shape: (n1, ..., nd), dtype: floating | integer.
        kernels (Sequence[np.ndarray]): One 1-D kernel per filtered axis, with any real dtype. A
            size-1 kernel ``[c]`` scales by ``c`` (the identity for ``[1.0]``), via ``convolve``'s
            scalar fast path.
            Shapes: (m1,), ..., dtype: floating | integer.
        axes (tuple[int, ...] | None): The data axes to filter, matching ``kernels`` in order
            (kernel ``i`` -> ``axes[i]``). The other axes are batch axes.
            Default: None, i.e. the last ``len(kernels)`` axes ``(-len(kernels), ..., -1)``.
        mode (PaddingMode | Sequence[PaddingMode]): Boundary handling per axis (see
            :func:`edgeless.convolve.convolve`), a single value or a sequence matching ``kernels``.
            Default: ``'ignore'``.
        cval (float | Sequence[float]): Value outside the array in ``'constant'`` mode, per axis or
            shared. Must be finite.
            Default: 0.0.
        normalize (bool | Sequence[bool]): Divide each 1-D output by the kernel weight on valid
            samples, per axis or shared. With an ``invalid_mask`` it must be the same on every axis
            (all True or all False).
            Default: False.
        invalid_mask (np.ndarray | None): Boolean array, True marks invalid samples to ignore. Meant
            to be used with ``normalize=True`` (see above); without it the output is biased.
            Shape: broadcastable to ``data.shape``, dtype: bool.
            Default: None.
        origin (int | Sequence[int]): Shift of the kernel centre per axis, forwarded to each 1-D
            :func:`convolve` (see its ``origin``), a single value or a sequence matching ``kernels``.
            Default: 0.
        output (np.ndarray | None): Destination to write into, instead of allocating. Must have
            shape ``data.shape`` and the returned dtype (``float32`` for float32 and smaller data,
            ``float64`` otherwise). May alias ``data``.
            Default: None.
        workers (int | None): Maximum number of threads, forwarded to :func:`convolve`.
            Default: None (all cores).
        chunk_bytes (int): Memory budget of the FFT buffers, forwarded to :func:`convolve`.
            Default: 16 MiB.
        weight_rtol (float | None): For a normalized masked filter, the relative weight below which
            an output is set to NaN (threshold ``weight_rtol * prod(sum(|kernel_i|))``, matching
            ``convolve``'s ``weight_rtol * sum(|kernel|)`` for the outer-product kernel).
            Default: ``1000 * eps``.

    Returns:
        np.ndarray: Filtered array of shape ``data.shape``, float32 for float32 (and smaller) data,
            float64 otherwise.

    Raises:
        ValueError: If a kernel is not 1-D, ``len(kernels)`` exceeds ``data.ndim`` (with
            ``axes=None``), an ``axes``/``mode``/``cval``/``normalize``/``origin`` sequence does not
            match ``kernels``, an axis is out of range or repeated, an ``origin`` is out of range,
            ``output`` does not have ``data.shape`` and the returned dtype, a ``cval`` is not finite,
            or a mask is given with a mixed ``normalize``.

    Examples:
        A separable box blur equals the N-D convolution with the outer-product kernel:

        >>> rng = np.random.default_rng(0)
        >>> image = rng.random((40, 41))
        >>> box = np.ones(5) / 5
        >>> blurred = separable_convolve(image, [box, box], mode="reflect")
        >>> ref = convolve(image, np.outer(box, box), mode="reflect")
        >>> bool(np.allclose(blurred, ref))
        True
    """
    data = np.asarray(data)
    dtype = np.result_type(data.dtype, np.float32)

    kernels = [np.asarray(k) for k in kernels]
    if any(k.ndim != 1 for k in kernels):
        raise ValueError("each kernel in `kernels` must be 1-D")
    count = len(kernels)

    axes = _resolve_axes(axes, data.ndim, count)
    modes: list[PaddingMode] = _normalize_sequence(mode, count, "mode")
    cvals = _normalize_sequence(cval, count, "cval")
    normalizes = _normalize_sequence(normalize, count, "normalize")
    origins = _normalize_sequence(origin, count, "origin")

    invalid_mask = _validate_invalid_mask(invalid_mask, data.shape)  # None if all-False
    output = _validate_output(output, data.shape, dtype)

    passes = list(zip(axes, kernels, modes, cvals, normalizes, origins, strict=True))

    if not passes:  # no kernels: a no-op (identity) filter.
        output[...] = data
        if invalid_mask is not None:
            # Match convolve's scalar/identity behavior: a normalized identity leaves a hole unknown
            # (NaN), an un-normalized one biases it to 0 (like `data * valid`).
            np.copyto(output, np.nan if np.any(normalize) else 0, where=invalid_mask)
        return output

    if invalid_mask is not None:
        if all(normalizes):  # exact masked normalized convolution: 2*N plain passes, divided once
            return _separable_normalized_masked(
                data,
                invalid_mask,
                [(axis, kernel, mode_, cval_, origin_) for axis, kernel, mode_, cval_, _, origin_ in passes],
                output=output,
                workers=workers,
                chunk_bytes=chunk_bytes,
                weight_rtol=weight_rtol,
            )
        if any(normalizes):  # some axes normalized, some not: the global division is not separable
            raise ValueError(
                "with an `invalid_mask`, `normalize` must be the same on every axis (all True or "
                "all False): a per-axis normalization is not separable across axes."
            )
        # Otherwise `normalize` is False on every axis: fall through to the biased fast loop below.

    # No-mask path, or mask + normalize all-False (biased, like convolve): one 1-D convolve per
    # axis, in place. An all-False mask is forwarded to the first pass only -- convolve zeroes the
    # invalid samples once there (and warns); every later pass reads the already-zeroed buffer.
    src = data
    for axis, kernel, mode_, cval_, normalize_, origin_ in passes:
        convolve(
            src,
            kernel,
            axes=(axis,),
            mode=mode_,
            cval=cval_,
            normalize=normalize_,
            invalid_mask=invalid_mask,
            origin=origin_,
            output=output,
            workers=workers,
            chunk_bytes=chunk_bytes,
            weight_rtol=weight_rtol,
        )
        src, invalid_mask = output, None  # mask applied once; later passes read the zeroed buffer

    return output


def _separable_normalized_masked(
    data: np.ndarray,
    invalid_mask: np.ndarray,
    passes: list[tuple[int, np.ndarray, PaddingMode, float, int]],  # axis, kernel, mode, cval, origin
    *,
    output: np.ndarray,
    workers: int | None,
    chunk_bytes: int,
    weight_rtol: float | None,
) -> np.ndarray:
    """Exact masked normalized convolution: ``conv(data * valid, G) / conv(valid, G)``, both separable.

    The ratio is not separable (there is no per-axis normalization), but the numerator and the
    weights are each a plain convolution with the separable kernel ``G``, so each is one 1-D pass per
    axis; the division happens once at the end. With a single mode this reproduces the single N-D
    normalized convolution with the outer-product kernel exactly.

    Per-axis modes and cvals are allowed: outside the array the validity map is 0 for ``'ignore'``,
    1 for ``'constant'`` (the outside is ``cval``, valid data) and follows the mode otherwise -- the
    same outside weight :func:`edgeless._precompute._border_corrections` adds to an N-D mask
    convolution.
    """
    dtype = output.dtype
    weights = (~invalid_mask).astype(dtype)  # validity map -> conv(valid, G)
    output[...] = data
    np.copyto(output, 0, where=invalid_mask)  # data * valid (NaNs under the mask are fine)

    abs_weight = 1.0  # sum(|G|) = prod(sum(|kernel_i|)) -> the "no valid sample" threshold scale
    for axis, kernel, mode, cval, origin in passes:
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
            origin=origin,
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
            origin=origin,
            output=weights,
            workers=workers,
            chunk_bytes=chunk_bytes,
        )
        abs_weight *= float(np.abs(kernel).sum())

    # No valid sample under the kernel -> NaN. The threshold matches convolve's default
    # (weight_rtol * sum(|outer-product kernel|)); weights are >= 0 for non-negative kernels.
    threshold = (1000 * np.finfo(dtype).eps if weight_rtol is None else weight_rtol) * abs_weight
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(output, weights, out=output)
    np.copyto(output, np.nan, where=weights <= threshold)
    return output


def separable_correlate(  # noqa: PLR0913
    data: np.ndarray,
    kernels: Sequence[np.ndarray],
    *,
    axes: tuple[int, ...] | None = None,
    mode: PaddingMode | Sequence[PaddingMode] = "ignore",
    cval: float | Sequence[float] = 0.0,
    normalize: bool | Sequence[bool] = False,
    invalid_mask: np.ndarray | None = None,
    origin: int | Sequence[int] = 0,
    output: np.ndarray | None = None,
    workers: int | None = None,
    chunk_bytes: int = 16 * 2**20,
    weight_rtol: float | None = None,
) -> np.ndarray:
    """Separable N-D cross-correlation: one 1-D :func:`edgeless.convolve.correlate` per axis.

    The correlation analogue of :func:`separable_convolve`: it reverses each 1-D kernel and maps the
    origin per axis (the same flip-and-shift :func:`edgeless.convolve.correlate` applies), then
    delegates to :func:`separable_convolve`. So it reproduces ``scipy.ndimage.correlate`` with the
    outer-product kernel for its modes, while keeping the separable cost. Every argument means what
    it does in :func:`separable_convolve`; the only difference is the kernel orientation (identical
    for symmetric kernels).

    Args:
        data (np.ndarray): Input d-dimensional array (see :func:`separable_convolve`).
        kernels (Sequence[np.ndarray]): One 1-D kernel per filtered axis (see :func:`separable_convolve`).
        axes (tuple[int, ...] | None): The data axes to filter (see :func:`separable_convolve`).
            Default: None (the last ``len(kernels)`` axes).
        mode (PaddingMode | Sequence[PaddingMode]): Boundary handling per axis.
            Default: ``'ignore'``.
        cval (float | Sequence[float]): Value outside the array in ``'constant'`` mode.
            Default: 0.0.
        normalize (bool | Sequence[bool]): Divide each 1-D output by the valid kernel weight.
            Default: False.
        invalid_mask (np.ndarray | None): Boolean array of samples to ignore.
            Default: None.
        origin (int | Sequence[int]): Shift of the kernel centre per axis, like
            ``scipy.ndimage.correlate``.
            Default: 0.
        output (np.ndarray | None): Destination to write into.
            Default: None.
        workers (int | None): Maximum number of threads.
            Default: None (all cores).
        chunk_bytes (int): Memory budget of the FFT buffers.
            Default: 16 MiB.
        weight_rtol (float | None): NaN threshold for a normalized masked filter.
            Default: ``1000 * eps``.

    Returns:
        np.ndarray: Filtered array of shape ``data.shape``, float32 for float32 (and smaller) data,
            float64 otherwise.

    Raises:
        ValueError: As :func:`separable_convolve`.

    Examples:
        A separable correlation equals the N-D correlation with the outer-product kernel:

        >>> rng = np.random.default_rng(0)
        >>> image = rng.random((30, 31))
        >>> k0, k1 = rng.random(4), rng.random(5)
        >>> out = separable_correlate(image, [k0, k1], mode="reflect")
        >>> import scipy.ndimage as ndi
        >>> ref = ndi.correlate(image, np.outer(k0, k1), mode="reflect")
        >>> bool(np.allclose(out, ref))
        True
    """
    kernels = [np.asarray(k) for k in kernels]
    origins = _normalize_sequence(origin, len(kernels), "origin")

    # Correlation = convolution with each 1-D kernel reversed; reversing an even-length kernel shifts
    # its centre by one sample, so the origin flips sign and gains -1 on even axes (see `correlate`).
    kernels = [np.flip(k) for k in kernels]
    origins = [-o - (1 if k.ndim == 1 and k.shape[0] % 2 == 0 else 0) for o, k in zip(origins, kernels, strict=True)]
    return separable_convolve(
        data,
        kernels,
        axes=axes,
        mode=mode,
        cval=cval,
        normalize=normalize,
        invalid_mask=invalid_mask,
        origin=origins,
        output=output,
        workers=workers,
        chunk_bytes=chunk_bytes,
        weight_rtol=weight_rtol,
    )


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
