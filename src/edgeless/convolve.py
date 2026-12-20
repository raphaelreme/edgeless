"""N-D 'same' FFT convolution: the engine behind :func:`convolve`.

Provides the public :func:`convolve` and its cross-correlation counterpart :func:`correlate`
(a convolution with a reversed kernel and a mapped origin). See their own docstrings for a more
complete documentation.

How each mode is computed with a circular FFT of length L per axis (rounded up
by ``scipy.fft.next_fast_len``):
* 'ignore' / 'constant': zeros in the buffer tail, L >= n + m/2 is enough. For
  'constant', the cval contribution is added afterwards as
  cval * (kernel weight falling outside), and with a mask that weight is added
  to the normalization weights (the outside is valid).
* 'wrap': this *is* circular convolution, so L = n with no padding.
* 'reflect' / 'mirror' / 'nearest': the extension is written into the buffer
  tail (right side after the data, left side at the end, where the circular
  indexing reads it), which needs L >= n + m - 1.

Blocks and threads: the batch axes (those not convolved) are cut into blocks
whose FFT buffers fit ``chunk_bytes`` in total. With several blocks, up to
``workers`` threads convolve different blocks at once (every step runs in
parallel); the cores left over, e.g. with a single block, go to the FFTs
themselves (``scipy.fft`` workers). The two levels never use more than
``workers`` threads together.

FFT backend: scipy.fft (pocketfft). Its outputs are allocated per block; each
block thread owns a padded input buffer, allocated once and reused.

The pipeline lives in sibling private modules: ``_modes`` (boundary-mode
vocabulary), ``_validation`` (argument checks), ``_geometry`` (FFT sizing),
``_precompute`` (kernel spectrum + border corrections), ``_extension``
(boundary extension), ``_fft_plan`` (the padded buffer + transforms),
``_chunking`` (batch-axis blocks) and ``_block`` (per-block numerics).
"""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from edgeless._block import _convolve_block, _Problem
from edgeless._chunking import _chunk_layout, _iter_blocks
from edgeless._fft_plan import _FFTPlan
from edgeless._geometry import _padded_shape
from edgeless._precompute import _border_corrections, _kernel_spectrum
from edgeless._validation import (
    _check_kernel_for_normalization,
    _convolve_with_scalar,
    _move_axes_last,
    _validate_cval,
    _validate_invalid_mask,
    _validate_kernel_and_axes,
    _validate_mode,
    _validate_origin,
    _validate_output,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from edgeless._modes import PaddingMode


def convolve(  # noqa: PLR0913
    data: np.ndarray,
    kernel: np.ndarray,
    *,
    axes: tuple[int, ...] | None = None,
    mode: PaddingMode = "ignore",
    cval: float = 0.0,
    normalize: bool = False,
    invalid_mask: np.ndarray | None = None,
    origin: int | Sequence[int] = 0,
    output: np.ndarray | None = None,
    workers: int | None = None,
    chunk_bytes: int = 16 * 2**20,
    weight_rtol: float | None = None,
) -> np.ndarray:
    """'same'-size, FFT-based N-D convolution of ``data`` with ``kernel``, optionally normalized.

    Computes the same result as ``scipy.ndimage.convolve`` (same "same"-size output, same kernel
    centre ``kernel[m // 2]``, same boundary modes), but with FFTs -- so the cost barely depends
    on the kernel size -- and in memory-bounded blocks over the axes that are not convolved. On
    top of ndimage it adds a border-aware default, normalization and an invalid-sample mask:

    * ``mode='ignore'`` (the default): the outside of the array is not data. With
      ``normalize=False`` this is exactly zero padding; with ``normalize=True`` the border is
      *ignored* and the outputs near it are re-weighted (see below) instead of being pulled
      towards 0.
    * ``normalize=True``: each output is divided by the sum of the kernel weights that fall on
      valid samples, ``conv(data * valid, k) / conv(valid, k)``. "Valid" excludes the ignored
      outside (``mode='ignore'``) and any ``invalid_mask`` samples; for the other modes with no
      mask the whole kernel is valid, so this simply divides by the kernel sum.
    * ``invalid_mask``: samples to ignore (holes, NaNs, saturated pixels...), meant to be used
      with ``normalize=True``. Their values are never used: the outputs there and around them
      become averages of the valid samples under the kernel (NaN if there is none), so holes get
      filled. Without ``normalize=True`` invalid samples are merely replaced by 0 and still
      counted as ordinary data (normalization is what down-weights them), which biases the output.
    * Every other ndimage mode (``'reflect'``, ``'constant'``, ``'nearest'``, ``'mirror'``,
      ``'wrap'`` and the ``grid-*`` aliases) treats the outside as data (an extension of the
      array, or ``cval``), so it counts as a valid sample when normalizing.

    Warning:
        ``normalize=True`` divides by a weight sum, which is only well-behaved for non-negative
        kernels. If the kernel sums to ~0 (any derivative kernel) a ``ValueError`` is raised, as
        no output would be correct. If the kernel has negative weights but sums away from 0, the
        individual outputs whose local valid weight lands near 0 are set to NaN (see
        ``weight_rtol``). Use ``normalize=False`` for derivative or negative kernels.

    Args:
        data (np.ndarray): Input d-dimensional array with any real dtype.
            Shape: (n1, ..., nd), dtype: floating | integer.
        kernel (np.ndarray): k-dimensional convolution kernel with any real dtype,
            with k <= d. With ``normalize=True`` prefer a non-negative kernel (see Warning).
            Shape: (m1, ..., mk), dtype: floating | integer.
        axes (tuple[int, ...] | None): The k data axes to convolve, matching the axes
            of the kernel in order. The other axes in ``data`` are seen as "batch" axes,
            that can be chunked over and convolved independently.
            Default: None, i.e. the last ``kernel.ndim`` axes ``(-kernel.ndim, ..., -1)``.
        mode (PaddingMode): Boundary handling. ``'ignore'``: no data outside the
            array (see above). The other modes are those of ``scipy.ndimage.convolve``
            and count the outside as data, also when normalizing.
            Default: ``'ignore'``.
        cval (float): Value outside the array in ``'constant'`` mode (unused by the other modes).
            With ``normalize=True`` these outside samples are valid data equal to ``cval``.
            Must be finite: for an unknown outside, use ``mode='ignore'``.
            Default: 0.0.
        normalize (bool): Divide each output by the sum of the kernel weights falling on valid samples.
            A sample is valid when it is not marked in ``invalid_mask``; outside the array, it is valid
            in every mode except ``'ignore'``. Outputs with no valid sample under the kernel are set
            to NaN (see ``weight_rtol``).
            Default: False.
        invalid_mask (np.ndarray | None): Boolean array, True marks invalid samples to ignore (replaced
            by 0 before convolving, so NaNs/Infs there are fine). NaNs in ``data`` are *not* detected
            automatically: pass ``invalid_mask=np.isnan(data)`` to ignore them. Meant to be used with
            ``normalize=True`` and this costs a second convolution (of the validity map) for normalization.
            Shape: broadcastable to ``data.shape``, dtype: bool.
            Default: None.
        origin (int | Sequence[int]): Shift of the kernel centre per convolved axis, like
            ``scipy.ndimage.convolve``. The centre is ``kernel.shape[i] // 2 + origin[i]`` on axis
            ``i``; a single value applies to every axis. Each must satisfy
            ``-(m // 2) <= origin <= (m - 1) // 2`` for its kernel size ``m``.
            Default: 0 (the ndimage centre ``m // 2``).
        output (np.ndarray | None): Destination array to write the result into, instead of allocating a
            new one. Must have shape ``data.shape`` and the dtype that would be returned (``float32``
            for float32 and smaller data, ``float64`` otherwise). May alias ``data`` to convolve in
            place: each block's data is copied into a private buffer before its output is written,
            so an aliased destination is safe.
            Default: None.
        workers (int | None): Maximum number of threads. With several blocks of batch slices, up to
            ``workers`` blocks are convolved at once, each by one thread, so loading, FFTs, normalization
            and output all run in parallel. Cores left over (e.g. a single image or volume, or fewer
            blocks than workers) are given to the FFTs (``scipy.fft``), which split the rows/columns
            of N-D transforms and long 1-D transforms. Use the number of physical (performance) cores
            for the best results.
            Default: None (all cores).
        chunk_bytes (int): Memory budget, in bytes, of the FFT buffers of all the blocks processed
            at once (shared by the block threads). Only used when there are batch axes to chunk over;
            a block holds at least one slice, so a single slice larger than ``chunk_bytes / workers``
            goes over it.
            Default: 16 MiB.
        weight_rtol (float | None): With ``normalize=True``, outputs whose kernel weight on valid
            samples is ``<= weight_rtol * sum(|kernel|)`` (no valid sample under the kernel, near a
            border or an invalid region) are set to NaN.
            Default: None (``1000 * eps`` of the computation dtype, above the FFT round-off).

    Returns:
        np.ndarray: Convolved array of shape ``data.shape``, float32 for float32
            (and smaller) data, float64 otherwise.

    Raises:
        TypeError: If ``data`` or ``kernel`` is complex, or ``origin`` is not integer(s).
        ValueError: If ``kernel.ndim > data.ndim``, ``len(axes) != kernel.ndim``,
            the axes are not unique, ``invalid_mask`` does not broadcast to
            ``data.shape``, ``output`` does not have ``data.shape`` and the
            returned dtype, ``mode`` is not a valid ``PaddingMode``, ``cval`` is
            not finite, an ``origin`` is out of range (or its sequence does not match the kernel),
            or ``normalize=True`` with a kernel summing to ~0.

    Examples:
        A uniform-disk blur whose borders are re-weighted instead of darkened:

        >>> rng = np.random.default_rng(0)
        >>> image = 1.0 + rng.random((64, 64))
        >>> yy, xx = np.ogrid[-7:8, -7:8]
        >>> disk = (yy**2 + xx**2 <= 7.0**2).astype(float)
        >>> blurred = convolve(image, disk, normalize=True)
        >>> blurred.shape, bool(blurred.min() > 1.0)
        ((64, 64), True)

        Fill NaN holes from their valid neighbours:

        >>> holes = image.copy()
        >>> holes[20:24, 30:34] = np.nan
        >>> filled = convolve(holes, disk, normalize=True, invalid_mask=np.isnan(holes))
        >>> bool(np.isfinite(filled).all())
        True

        Same result as ``scipy.ndimage.convolve`` for its modes, here with an arbitrary 1-D
        kernel along axis 1 of a stack of images:

        >>> import scipy.ndimage as ndi
        >>> kernel = rng.random(9)
        >>> stack = rng.random((3, 64, 64))
        >>> out = convolve(stack, kernel, axes=(1,), mode="reflect")
        >>> bool(np.allclose(out, ndi.convolve1d(stack, kernel, axis=1, mode="reflect")))
        True
    """
    # Input validation, squeeze & normalize axes --------------------------------------------------
    data, kernel = np.asarray(data), np.asarray(kernel)
    kernel, axes, origins = _validate_kernel_and_axes(data, kernel, axes, origin)
    mode = _validate_mode(mode)
    cval = _validate_cval(cval)
    invalid = _validate_invalid_mask(invalid_mask, data.shape)

    # Always output floats (float32 or float64 depending on the data input)
    # In fourier space, we use complex (complex64 or complex128 depending on the data input)
    dtype = np.result_type(data.dtype, np.float32)
    complex_dtype = np.result_type(dtype, np.complex64)

    if invalid is not None and not normalize:
        warnings.warn(
            "`invalid_mask` without `normalize=True`: invalid samples are treated as 0, "
            "which biases the output towards 0 around them.",
            stacklevel=2,
        )

    if weight_rtol is None:
        weight_rtol = 1000 * np.finfo(dtype).eps

    weight_threshold = _check_kernel_for_normalization(kernel, weight_rtol, normalize=normalize)

    workers = workers or os.cpu_count() or 1

    output = _validate_output(output, data.shape, dtype)

    if kernel.ndim == 0:  # Edge case where kernel is a singleton
        return _convolve_with_scalar(data, kernel.item(), invalid, dtype, normalize=normalize, output=output)

    # Output allocations and views ----------------------------------------------------------------
    # Views with the convolved axes last: (*batch_shape, *conv_shape)
    # Add a batch axis if None is present
    data_view = _move_axes_last(data, axes)
    output_view = _move_axes_last(output, axes)
    invalid_view = None if invalid is None else _move_axes_last(invalid, axes)

    n_conv = len(axes)
    batch_shape, conv_shape = data_view.shape[:-n_conv], data_view.shape[-n_conv:]

    if not batch_shape:  # no axis to chunk over: add a dummy one of length 1
        data_view, output_view = data_view[None], output_view[None]
        invalid_view = None if invalid_view is None else invalid_view[None]
        batch_shape = (1,)

    # Kernel padding and spectrum & Border corrections --------------------------------------------
    padded_shape = _padded_shape(conv_shape, kernel.shape, mode, origins)
    kernel_spectrum = _kernel_spectrum(kernel, padded_shape, dtype, workers, origins)
    corrections = _border_corrections(
        conv_shape,
        kernel,
        mode,
        cval,
        weight_threshold=weight_threshold,
        dtype=dtype,
        origins=origins,
        normalize=normalize,
        has_mask=invalid is not None,
    )

    # Chunking: blocks (1, ..., 1, chunk_length, *batch_shape[split_axis + 1:]) -------------------
    split_axis, chunk_length = _chunk_layout(batch_shape, padded_shape, dtype, complex_dtype, chunk_bytes, workers)
    blocks = list(_iter_blocks(batch_shape, split_axis, chunk_length))

    # Threads: blocks in parallel first, the cores left over go to the FFTs -----------------------
    block_threads = min(workers, len(blocks))
    fft_workers = max(1, workers // block_threads)

    # One FFT plan (padded buffer) per block thread -----------------------------------------------
    plans = [
        _FFTPlan.create(
            (chunk_length, *batch_shape[split_axis + 1 :]),
            conv_shape,
            padded_shape,
            kernel.shape,
            mode=mode,
            dtype=dtype,
            workers=fft_workers,
            origins=origins,
            with_scratch_mask=invalid is not None,
        )
        for _ in range(block_threads)
    ]
    problem = _Problem(data_view, output_view, invalid_view, kernel_spectrum, corrections, weight_threshold, normalize)

    # Compute through all the blocks --------------------------------------------------------------
    if block_threads == 1:
        for block, count in blocks:
            _convolve_block(problem, plans[0], block, count)
    else:

        def run_thread(thread: int) -> None:  # blocks thread, thread + block_threads, ...
            for block, count in blocks[thread::block_threads]:
                _convolve_block(problem, plans[thread], block, count)

        with ThreadPoolExecutor(block_threads) as pool:
            list(pool.map(run_thread, range(block_threads)))  # list(): re-raises errors from the threads

    return output


def correlate(  # noqa: PLR0913
    data: np.ndarray,
    kernel: np.ndarray,
    *,
    axes: tuple[int, ...] | None = None,
    mode: PaddingMode = "ignore",
    cval: float = 0.0,
    normalize: bool = False,
    invalid_mask: np.ndarray | None = None,
    origin: int | Sequence[int] = 0,
    output: np.ndarray | None = None,
    workers: int | None = None,
    chunk_bytes: int = 16 * 2**20,
    weight_rtol: float | None = None,
) -> np.ndarray:
    """'same'-size, FFT-based N-D cross-correlation of ``data`` with ``kernel``.

    Correlation is :func:`convolve` with the kernel reversed along every axis and the centre placed
    as ``scipy.ndimage.correlate`` does, so ``correlate(data, kernel, mode=m, origin=o)`` reproduces
    ``scipy.ndimage.correlate(data, kernel, mode=m, origin=o)`` for its boundary modes. It is a thin
    wrapper: it flips the kernel (``np.flip``) and maps the origin per axis, then delegates to
    :func:`convolve` -- so it inherits the FFT engine, the border-aware default, normalization and
    the invalid-sample mask. The flip is a one-time, kernel-sized operation (and a no-op for a
    symmetric kernel); the convolution cost is identical.

    All arguments mean exactly what they do in :func:`convolve` (see there). The only difference is
    the kernel orientation: convolution reads ``kernel[::-1]``, correlation reads ``kernel`` as laid
    out. For a symmetric kernel the two are identical.

    Args:
        data (np.ndarray): Input d-dimensional array with any real dtype.
        kernel (np.ndarray): k-dimensional correlation kernel, k <= d.
        axes (tuple[int, ...] | None): The k data axes to correlate, matching ``kernel`` in order.
            Default: None (the last ``kernel.ndim`` axes).
        mode (PaddingMode): Boundary handling (see :func:`convolve`).
            Default: ``'ignore'``.
        cval (float): Value outside the array in ``'constant'`` mode.
            Default: 0.0.
        normalize (bool): Divide each output by the kernel weight on valid samples (see :func:`convolve`).
            Default: False.
        invalid_mask (np.ndarray | None): Samples to ignore (see :func:`convolve`).
            Default: None.
        origin (int | Sequence[int]): Shift of the kernel centre per axis, like
            ``scipy.ndimage.correlate``.
            Default: 0.
        output (np.ndarray | None): Destination array (see :func:`convolve`).
            Default: None.
        workers (int | None): Maximum number of threads (see :func:`convolve`).
            Default: None (all cores).
        chunk_bytes (int): Memory budget of the FFT buffers (see :func:`convolve`).
            Default: 16 MiB.
        weight_rtol (float | None): NaN threshold for normalization (see :func:`convolve`).
            Default: None.

    Returns:
        np.ndarray: Correlated array of shape ``data.shape``, float32 for float32 (and smaller) data,
            float64 otherwise.

    Raises:
        Same as :func:`convolve`.

    Examples:
        Matches ``scipy.ndimage.correlate`` for its boundary modes (here an asymmetric kernel, where
        correlation and convolution differ):

        >>> import numpy as np
        >>> import scipy.ndimage as ndi
        >>> rng = np.random.default_rng(0)
        >>> image = rng.standard_normal((32, 33))
        >>> kernel = rng.standard_normal((4, 5))
        >>> out = correlate(image, kernel, mode="reflect")
        >>> bool(np.allclose(out, ndi.correlate(image, kernel, mode="reflect")))
        True
    """
    kernel = np.asarray(kernel)
    origins = _validate_origin(origin, kernel.shape)

    # Correlation = convolution with the kernel reversed on every axis. Reversing an even-length
    # kernel shifts its centre by one sample, so the origin flips sign and gains -1 on even axes
    # (the same relation scipy's convolve1d uses over correlate1d).
    origins = tuple(-o - (1 if m % 2 == 0 else 0) for o, m in zip(origins, kernel.shape, strict=True))
    return convolve(
        data,
        np.flip(kernel),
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
