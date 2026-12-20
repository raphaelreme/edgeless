"""Per-call, data-independent precomputations: the kernel spectrum and the border corrections.

Both are computed once in :func:`edgeless.convolve.convolve` from the shapes, kernel and
mode, then reused for every block.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import scipy.fft as sfft

if TYPE_CHECKING:
    from edgeless._modes import PaddingMode


def _kernel_spectrum(
    kernel: np.ndarray,
    padded_shape: tuple[int, ...],
    dtype: np.dtype,
    workers: int,
    origins: tuple[int, ...],
) -> np.ndarray:
    """`rfftn` of the kernel placed with its centre (m // 2 + origin) at index 0.

    Element j goes to index (j - centre) mod L, centre = m // 2 + origin (origin == 0 is ndimage's
    default m // 2). When the kernel is longer than L ('wrap' on a short axis) elements landing on
    the same index are summed (exactly a periodic convolution).

    The 1/prod(padded_shape) of the inverse FFT is folded in here, so the
    backward transforms can run unnormalized. The FFT runs in the computation
    dtype with ``workers`` threads: it is as large as the data FFT of one slice.
    The scaling and the cast are applied to the small kernel before placing it,
    so the full-size array is written once and transformed in place.
    """
    placed = np.zeros(padded_shape, dtype)

    positions = [
        (np.arange(m) - (m // 2 + origin)) % L for m, L, origin in zip(kernel.shape, padded_shape, origins, strict=True)
    ]
    np.add.at(placed, np.ix_(*positions), (kernel / np.prod(padded_shape)).astype(dtype))

    return sfft.rfftn(placed, workers=workers, overwrite_x=True)


@dataclass
class _BorderCorrections:
    """Data-independent terms applied to each chunk (None = nothing to apply).

    If `invalid_mask` is given, `inverse_weights` is computed later as a second convolution.
    """

    cval_term: np.ndarray | None = None  # added to the numerator
    inverse_weights: np.ndarray | np.floating | None = None  # multiplies the result (normalize, no mask)
    outside_weights: np.ndarray | None = None  # added to the mask weights (normalize, mask)


def _border_corrections(  # noqa: PLR0913
    conv_shape: tuple[int, ...],
    kernel: np.ndarray,
    mode: PaddingMode,
    cval: float,
    weight_threshold: float,
    dtype: np.dtype,
    origins: tuple[int, ...],
    *,
    normalize: bool,
    has_mask: bool,
) -> _BorderCorrections:
    """Data-independent terms applied to each chunk after the FFT convolution.

    The FFT loop computes the zero-padded result in 'ignore' and 'constant'
    modes (and the complete result in the other modes). With inside = kernel
    weight overlapping the array (`_overlap_sum`) and outside = sum(kernel) - inside,
    this returns what turns the FFT result into the requested one:

    * cval_term ('constant', cval != 0): cval * outside, added to the numerator,
      with or without normalization.
    * inverse_weights (normalize, no mask): 1 / (kernel weight on valid data).
      'ignore': 1 / inside, smaller weight near the borders (NaN where inside is
      ~0, as for outputs with no valid sample around holes).
      Other modes: 1 / sum(kernel), since the outside counts as data and the
      full kernel always sees valid samples.
    * outside_weights (normalize, mask, 'constant'): outside, added to the
      weights of the second (mask) convolution, whose zero padding would
      otherwise treat the outside as invalid.
    """
    total = kernel.sum()

    @cache
    def inside() -> np.ndarray:  # computed at most once, only if a term needs it
        return _overlap_sum(conv_shape, kernel, origins)

    corrections = _BorderCorrections()

    # 1. cval_term: the outside holds cval, the FFT used zeros
    if mode == "constant" and cval != 0:
        corrections.cval_term = (cval * (total - inside())).astype(dtype)

    # 2. inverse_weights: normalize without mask, the weights only depend on position
    if normalize and not has_mask:
        if mode == "ignore":  # outside ignored: partial kernel near borders
            # No valid sample under the kernel -> NaN, as around invalid samples
            with np.errstate(divide="ignore"):
                inverse = np.reciprocal(inside(), dtype=dtype)  # computed and stored in the output dtype
            np.copyto(inverse, np.nan, where=np.abs(inside()) <= weight_threshold)
            corrections.inverse_weights = inverse

        else:  # outside is data (cval or extension): full kernel everywhere
            corrections.inverse_weights = dtype.type(1.0 / total)

    # 3. outside_weights: normalize with mask, the zero-padded mask convolution
    #    must count the outside as valid ('constant'; the extension modes extend
    #    the validity map themselves, 'ignore' keeps it invalid)
    if normalize and has_mask and mode == "constant":
        corrections.outside_weights = (total - inside()).astype(dtype)

    return corrections


def _overlap_sum(conv_shape: tuple[int, ...], kernel: np.ndarray, origins: tuple[int, ...]) -> np.ndarray:
    """Sum of the kernel weights overlapping the array at each output.

    Along one axis, for output i, element j reads input[i + centre - j] (centre = m//2 + origin), so
    the elements inside the array form the range [lo, hi) with lo = max(0, i + centre - n + 1) and
    hi = min(m, i + centre + 1), whatever the other axes. Summing that range for every i is a
    difference of cumulative sums. Doing it one axis at a time turns ``kernel.shape`` into
    ``conv_shape`` axis by axis; only the last step works on the full output shape.
    """
    partial = kernel
    for axis, (n, m, origin) in enumerate(zip(conv_shape, kernel.shape, origins, strict=True)):
        shifted = np.arange(n) + (m // 2 + origin)
        lo, hi = np.maximum(0, shifted - n + 1), np.minimum(m, shifted + 1)

        pad = [(0, 0)] * kernel.ndim
        pad[axis] = (1, 0)  # cumulative[k] = sum of the first k elements along `axis`
        cumulative = np.cumsum(np.pad(partial, pad), axis=axis)
        partial = np.take(cumulative, hi, axis=axis) - np.take(cumulative, lo, axis=axis)
    return partial
