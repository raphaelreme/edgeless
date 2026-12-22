"""Dimension definitions and problem construction for the filter benchmark.

Each filter figure overlays the three dimensions (1-D / 2-D / 3-D), sweeping the filter's natural
knob (``sigma`` for the Gaussian, ``size`` for the box) along the x-axis. To make the three curves
comparable, every dimension's input holds the **same total number of elements** ``TOTAL_ELEMENTS``,
split into a *realistic* ``(batch, extent)`` for that dimension rather than a shared batch and a
derived extent:

* **1-D** -- ``(1024, 16384)``: many ~10^4-long signals.
* **2-D** -- ``(16, 1024, 1024)``: a stack of images.
* **3-D** -- ``(1, 256, 256, 256)``: a single volume.

``1024 * 16384 == 16 * 1024 ** 2 == 1 * 256 ** 3 == 2 ** 24``, so the total data (64 MiB float32) --
and hence the memory floor -- matches across dimensions. Runtime is not forced equal: it scales with
``sum(log2 extent)`` over the filtered axes (14 / 20 / 24 for 1-D / 2-D / 3-D), the genuine cost of a
separable filter doing ``conv_ndim`` passes; on log-log the three still sit in one frame.

Because the filters are **separable** (one 1-D :func:`edgeless.convolve.convolve` per axis), every
pass chunks over *all* the other axes -- even the ``batch=1`` 3-D volume presents ~256*256 slices per
pass -- so edgeless's peak memory stays bounded by ``chunk_bytes`` in every dimension, with no
single-volume blow-up. The filtered axes are always the *last* ``conv_ndim`` axes (one leading batch
axis, matching edgeless's and scipy's ``axes``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

TOTAL_ELEMENTS = 2**24  # total elements per input, shared by every dimension (see module docstring)

# The filters compared, each sweeping its own natural knob (gaussian_laplace and
# gaussian_gradient_magnitude sweep sigma like gaussian).
FILTERS = ("gaussian", "uniform", "gaussian_laplace", "gaussian_gradient_magnitude")

# Per-filter x-axis sweep (per axis); kernels larger than the extent are kept (see kernel_size).
GAUSSIAN_SIGMAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
UNIFORM_SIZES = (3, 5, 9, 17, 33, 65, 129, 257, 513)


@dataclass(frozen=True)
class FilterDim:
    """One dimension of the filter benchmark: a realistic ``(batch, extent)`` input of fixed total size.

    The array shape is ``(batch, *(extent,) * conv_ndim)``; the filter is applied over the last
    ``conv_ndim`` axes with the leading batch axis left untouched. ``batch * extent ** conv_ndim`` is
    :data:`TOTAL_ELEMENTS` for every dimension.
    """

    name: str
    conv_ndim: int
    extent: int
    batch: int


DIMS: dict[str, FilterDim] = {
    "1d": FilterDim("1d", 1, 16384, 1024),  # (1024, 16384)       -- many 1-D signals
    "2d": FilterDim("2d", 2, 1024, 16),  # (16, 1024, 1024)    -- a stack of images
    "3d": FilterDim("3d", 3, 256, 1),  # (1, 256, 256, 256)  -- a single volume
}
assert all(dim.batch * dim.extent**dim.conv_ndim == TOTAL_ELEMENTS for dim in DIMS.values())  # equal total


def param_sweep(filter_name: str) -> tuple[float, ...]:
    """The default x-axis sweep (sigmas for the Gaussian family, sizes for the ``uniform`` box)."""
    return UNIFORM_SIZES if filter_name == "uniform" else GAUSSIAN_SIGMAS


def kernel_size(filter_name: str, param: float) -> int:
    """1-D kernel length the filter builds for ``param`` (recorded per point for annotation).

    Gaussian family (``gaussian`` / ``gaussian_laplace`` / ``gaussian_gradient_magnitude``):
    ``2 * int(truncate * sigma + 0.5) + 1`` with the default ``truncate=4`` (matching
    :func:`edgeless.filters.gaussian_filter` and ``scipy.ndimage``). Box: ``size`` itself. The sweep
    does not skip kernels larger than the extent -- both libraries handle those (reflect folds the
    signal) and still agree, so every dimension runs the full sweep.
    """
    if filter_name == "uniform":
        return int(param)
    return 2 * int(4.0 * param + 0.5) + 1


def conv_axes(dim: FilterDim) -> tuple[int, ...]:
    """Indices of the filtered axes: the last ``conv_ndim`` axes (after the single leading batch axis)."""
    return tuple(range(1, 1 + dim.conv_ndim))


def array_shape(dim: FilterDim) -> tuple[int, ...]:
    """Full input array shape: the leading batch axis then ``conv_ndim`` axes of ``extent``."""
    return (dim.batch, *(dim.extent,) * dim.conv_ndim)


def make_data(dim: FilterDim, dtype: np.dtype, rng: np.random.Generator) -> np.ndarray:
    """Random input for the dimension (values are irrelevant to runtime; the filters build their own kernels)."""
    return rng.standard_normal(array_shape(dim)).astype(dtype)
