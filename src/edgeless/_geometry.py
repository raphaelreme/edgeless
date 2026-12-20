"""FFT sizing: how far the kernel reaches, the padded FFT length and the rfftn spectrum shape."""

from __future__ import annotations

from typing import TYPE_CHECKING

import scipy.fft as sfft

if TYPE_CHECKING:
    from edgeless._modes import PaddingMode


def _kernel_reach(m: int, origin: int = 0) -> tuple[int, int]:
    """How far output i reads before and after itself, with the centre at m // 2 + origin.

    Element j is applied to input[i + centre - j] (centre = m // 2 + origin), so output i reads from
    i - (m - 1 - centre) to i + centre. With origin == 0 this is ndimage's default centre m // 2.
    """
    centre = m // 2 + origin
    return m - 1 - centre, centre


def _padded_shape(
    conv_shape: tuple[int, ...],
    kernel_shape: tuple[int, ...],
    mode: PaddingMode,
    origins: tuple[int, ...],
) -> tuple[int, ...]:
    """FFT length per axis, for a circular convolution equal to the wanted one.

    * 'wrap': L = n (circular convolution is periodic extension).
    * 'ignore' / 'constant': zeros before and after may share the tail, so L must only
      keep reads before the start in the zero tail (L >= n + before), keep
      reads past the end off the data (L >= n + after) and hold the kernel
      (L >= m).
    * other modes: before and after extensions differ, so both must fit
      separately: L >= n + before + after = n + m - 1.

    Each dimension is extended up to the next fast length (see `scipy.fft.next_fast_length`.)
    """
    shape = []
    for n, m, origin in zip(conv_shape, kernel_shape, origins, strict=True):
        before, after = _kernel_reach(m, origin)
        if "wrap" in mode:
            shape.append(n)
            continue

        minimum = max(n + before, n + after, m) if mode in ("ignore", "constant") else n + before + after
        shape.append(sfft.next_fast_len(minimum, real=True))

    return tuple(shape)


def _spectrum_shape(padded_shape: tuple[int, ...]) -> tuple[int, ...]:
    """Shape of ``rfftn`` output.

    Real input has a symmetric spectrum, so only L // 2 + 1 frequencies are kept along the last axis.
    """
    return (*padded_shape[:-1], padded_shape[-1] // 2 + 1)
