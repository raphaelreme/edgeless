"""Boundary extension inside the padded buffer.

For 'reflect' / 'mirror' / 'nearest', build the (destination, source) slice pairs that
write the mode's extension into the tail of the padded buffer, where the circular FFT
indexing reads it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from edgeless._geometry import _kernel_reach

if TYPE_CHECKING:
    from edgeless._modes import PaddingMode


def _source_indices(virtual: np.ndarray, n: int, mode: PaddingMode) -> np.ndarray:
    """Index of the data sample that an out-of-range index reads in ``mode``."""
    if mode == "nearest":
        return np.clip(virtual, 0, n - 1)
    if mode == "reflect":  # d c b a | a b c d | d c b a   (period 2n)
        folded = virtual % (2 * n)
        return np.where(folded < n, folded, 2 * n - 1 - folded)
    if "mirror" in mode:  # d c b | a b c d | c b a       (period 2n - 2)
        if n == 1:
            return np.zeros_like(virtual)
        period = 2 * n - 2
        folded = virtual % period
        return np.where(folded < n, folded, period - folded)
    raise ValueError(mode)


def _extension_copies(n: int, padded: int, m: int, mode: PaddingMode, origin: int = 0) -> list[tuple[slice, slice]]:
    """(destination, source) slice pairs that write the extension of one axis.

    The data occupies [0, n). Reads past the end (n, ..., n+after-1) are
    stored right after it; reads before the start (-before, ..., -1) are
    stored at the end of the buffer (L-before, ..., L-1), where the circular
    indexing of the FFT reads them. Consecutive positions whose sources are
    consecutive (step +1 or -1) or equal (step 0, 'nearest') are merged into
    one slice copy. ``origin`` shifts the reach (see :func:`_kernel_reach`).
    """
    before, after = _kernel_reach(m, origin)
    destinations = np.r_[np.arange(n, n + after), np.arange(padded - before, padded)]
    virtual = np.r_[np.arange(n, n + after), np.arange(-before, 0)]
    sources = _source_indices(virtual, n, mode)

    copies, start = [], 0
    while start < len(destinations):
        stop, step = start + 1, 0
        while stop < len(destinations) and destinations[stop] == destinations[stop - 1] + 1:
            source_step = sources[stop] - sources[stop - 1]
            if abs(source_step) > 1 or (stop - start > 1 and source_step != step):
                break
            step, stop = source_step, stop + 1
        copies.append(_slice_pair(destinations[start:stop], sources[start:stop], step))
        start = stop
    return copies


def _slice_pair(destinations: np.ndarray, sources: np.ndarray, step: int) -> tuple[slice, slice]:
    """Slices for one run: step +1 / -1 (reversed) / 0 (one sample, broadcast)."""
    dst = slice(int(destinations[0]), int(destinations[-1]) + 1)
    first, last = int(sources[0]), int(sources[-1])
    if step == 0:
        src = slice(first, first + 1)
    elif step == 1:
        src = slice(first, last + 1)
    else:
        src = slice(first, last - 1 if last > 0 else None, -1)
    return dst, src
