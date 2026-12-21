"""The two filter backends compared, as uniform ``(data, param, axes) -> array`` calls.

For each filter (``gaussian`` / ``uniform`` / ``gaussian_laplace``) this builds exactly two curves --
``edgeless`` and the matching ``scipy.ndimage`` filter -- run on the **identical** computation: a
plain ``mode='reflect'`` pass with no normalization. Under ``mode='reflect'`` edgeless's filters
resolve ``normalize=False`` (a plain separable convolution/correlation equal to ``scipy.ndimage``,
pinned by ``tests/``), so the only difference is the implementation (edgeless's parallel block-FFT
engine vs ndimage's direct separable correlation / running-sum box / spatial derivative sum).
``gaussian_laplace`` uses the default ``separable=True`` (``d`` order-2 Gaussian passes summed, like
ndimage), not the single-kernel path. The batch axis is left unfiltered on both sides via ``axes``.
``param`` is the filter's natural knob: ``sigma`` for the Gaussian (and its Laplacian), ``size`` for the box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import scipy.ndimage as ndi

from edgeless.filters import gaussian_filter, gaussian_laplace, uniform_filter

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

# Both libraries run this plain mode, so edgeless and ndimage compute the identical result.
MATCHED_MODE: Literal["reflect"] = "reflect"


@dataclass(frozen=True)
class FilterMethod:
    """One benchmarked curve: its library (for plot styling) and the ``(data, param, axes)`` call."""

    library: str
    fn: Callable[[np.ndarray, float, tuple[int, ...]], np.ndarray]


def build_filter_methods(filter_name: str, workers: int | None) -> list[FilterMethod]:
    """Build the edgeless and ndimage callables for ``filter_name`` (edgeless uses ``workers`` threads)."""
    if filter_name == "gaussian":

        def edgeless_fn(data: np.ndarray, param: float, axes: tuple[int, ...]) -> np.ndarray:
            return gaussian_filter(data, sigma=param, axes=axes, mode=MATCHED_MODE, workers=workers)

        def ndimage_fn(data: np.ndarray, param: float, axes: tuple[int, ...]) -> np.ndarray:
            return ndi.gaussian_filter(data, sigma=param, axes=axes, mode=MATCHED_MODE)

    elif filter_name == "uniform":

        def edgeless_fn(data: np.ndarray, param: float, axes: tuple[int, ...]) -> np.ndarray:
            return uniform_filter(data, size=int(param), axes=axes, mode=MATCHED_MODE, workers=workers)

        def ndimage_fn(data: np.ndarray, param: float, axes: tuple[int, ...]) -> np.ndarray:
            return ndi.uniform_filter(data, size=int(param), axes=axes, mode=MATCHED_MODE)

    elif filter_name == "gaussian_laplace":

        def edgeless_fn(data: np.ndarray, param: float, axes: tuple[int, ...]) -> np.ndarray:
            return gaussian_laplace(data, sigma=param, axes=axes, mode=MATCHED_MODE, separable=True, workers=workers)

        def ndimage_fn(data: np.ndarray, param: float, axes: tuple[int, ...]) -> np.ndarray:
            return ndi.gaussian_laplace(data, sigma=param, axes=axes, mode=MATCHED_MODE)

    else:
        raise ValueError(f"unknown filter {filter_name!r}; expected 'gaussian', 'uniform' or 'gaussian_laplace'")

    return [FilterMethod("edgeless", edgeless_fn), FilterMethod("ndimage", ndimage_fn)]
