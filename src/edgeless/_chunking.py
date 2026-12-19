"""Chunking: split the batch axes into memory-bounded blocks and iterate over them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from edgeless._geometry import _spectrum_shape

if TYPE_CHECKING:
    from collections.abc import Generator


def _chunk_layout(
    batch_shape: tuple[int, ...],
    padded_shape: tuple[int, ...],
    dtype: np.dtype,
    complex_dtype: np.dtype,
    chunk_bytes: int,
    workers: int,
) -> tuple[int, int]:
    """Choose blocks of the batch axes that fit the memory budget.

    A block is (1, ..., 1, chunk_length, *batch_shape[split_axis + 1:]): one
    index on the axes before ``split_axis``, ``chunk_length`` indices on it and
    everything after it. Slicing such a block is always a view (any strides,
    moved axes, broadcast masks), unlike reshaping the batch axes into one.

    Up to ``workers`` blocks are processed at once, so each block gets
    ``1 / workers`` of the budget, and holds at most ``1 / workers`` of the
    slices, so that there are enough blocks to keep the threads busy.
    ``split_axis`` is the outermost axis for which the slices after it fit a
    block; with a single slice over budget, blocks of one slice are used.
    """
    bytes_per_slice = (
        2 * np.prod(padded_shape) * dtype.itemsize  # padded input + padded output
        + np.prod(_spectrum_shape(padded_shape)) * complex_dtype.itemsize
    )
    n_slices = int(np.prod(batch_shape, dtype=np.int64))
    threads = min(workers, n_slices)
    slices_in_budget = int(chunk_bytes // bytes_per_slice)
    slices_per_chunk = max(1, min(slices_in_budget // threads, -(-n_slices // threads)))

    for split_axis in range(len(batch_shape)):
        slices_per_index = int(np.prod(batch_shape[split_axis + 1 :], dtype=np.int64))
        if slices_per_index <= slices_per_chunk:
            return split_axis, min(batch_shape[split_axis], slices_per_chunk // slices_per_index)

    raise AssertionError("unreachable: the last batch axis always fits")  # pragma: no cover


def _iter_blocks(
    batch_shape: tuple[int, ...], split_axis: int, chunk_length: int
) -> Generator[tuple[tuple[int | slice, ...], int], None, None]:
    """Yield blocks (`index`, `count`).

    `index` selects one block of the batch axes (`data[index]` is a view).
    `count` is its length along `split_axis`.
    """
    length = batch_shape[split_axis]
    for outer in np.ndindex(*batch_shape[:split_axis]):
        for start in range(0, length, chunk_length):
            stop = min(start + chunk_length, length)
            yield (*outer, slice(start, stop)), stop - start
