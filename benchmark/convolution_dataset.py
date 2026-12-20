"""Scenario definitions and problem construction for the convolution benchmark.

Each scenario fixes a large input and varies only the kernel size (the x-axis), so the plots
isolate how runtime scales with the kernel. The convolved axes are always the *last*
``conv_ndim`` axes of the array (matching edgeless's default ``axes``); any leading axes are batch
dimensions convolved independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class Scenario:
    """One benchmark scenario: a fixed batch/input layout with a swept kernel size.

    The array shape is ``batch_shape + (input_size,) * conv_ndim``; the kernel shape is
    ``(kernel_size,) * conv_ndim`` applied over the last ``conv_ndim`` axes.
    """

    name: str
    batch_shape: tuple[int, ...]
    conv_ndim: int
    input_size: int
    kernel_sizes: tuple[int, ...]


SCENARIOS: dict[str, Scenario] = {
    "1d": Scenario("1d", (), 1, 1_000_000, (3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047)),
    "2d": Scenario("2d", (), 2, 1024, (3, 5, 9, 17, 33, 65, 129, 257)),
    "3d": Scenario("3d", (), 3, 128, (3, 5, 7, 9, 13, 17, 25, 33)),
    "batch1d": Scenario("batch1d", (8, 8, 8), 1, 16384, (3, 7, 15, 31, 63, 127, 255, 511)),
    "batch2d": Scenario("batch2d", (8, 8), 2, 512, (3, 5, 9, 17, 33, 65, 129)),
}


def conv_axes(scenario: Scenario) -> tuple[int, ...]:
    """Indices of the convolved axes (the last ``conv_ndim`` axes of the array)."""
    ndim = len(scenario.batch_shape) + scenario.conv_ndim
    return tuple(range(ndim - scenario.conv_ndim, ndim))


def array_shape(scenario: Scenario, input_size: int) -> tuple[int, ...]:
    """Full input array shape for the scenario at a given fixed input extent."""
    return (*scenario.batch_shape, *(input_size,) * scenario.conv_ndim)


def make_problem(
    scenario: Scenario, input_size: int, kernel_size: int, dtype: np.dtype, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(data, kernel)`` for the scenario.

    The kernel is **non-negative** (uniform in ``[0, 1)``): normalized convolution assumes a
    non-negative kernel, and it keeps edgeless's negative-weight path (and its warning) out of the
    timing. Values are otherwise irrelevant to runtime.
    """
    data = rng.standard_normal(array_shape(scenario, input_size)).astype(dtype)
    kernel = rng.random((kernel_size,) * scenario.conv_ndim).astype(dtype)
    return data, kernel
