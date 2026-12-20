"""The convolution backends compared in the benchmark, as uniform ``(data, kernel) -> array`` calls.

For a scenario this builds the nine overlaid curves: each of ``scipy.signal.fftconvolve``,
``scipy.ndimage`` and ``edgeless`` gets a zero-pad, a reflect, and a zero-pad-with-normalization
variant. ``signal_fft`` reflect is done via manual padding; its normalize and ``ndimage``'s are the
naive baseline (a second convolution of an all-ones weight map, then a division), whereas
``edgeless`` normalizes in a single call. The ndimage curve uses ``convolve1d`` for a 1-D kernel and
``convolve`` otherwise; the signal curves get the kernel broadcast to the input's ndim and an
explicit ``axes``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig

from benchmark.convolution_dataset import conv_axes
from edgeless.convolve import convolve

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchmark.convolution_dataset import Scenario


@dataclass(frozen=True)
class Method:
    """One benchmarked curve: a label, its library/variant (for plot styling), and the call."""

    label: str
    library: str
    variant: str
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray]


def build_methods(scenario: Scenario, workers: int | None) -> list[Method]:
    """Build the nine method callables for ``scenario`` (edgeless runs with ``workers`` FFT threads)."""
    axes = conv_axes(scenario)
    axis = axes[0]  # single convolved axis, for the 1-D kernel (convolve1d) path
    one_d_kernel = scenario.conv_ndim == 1

    def broadcast_kernel(data: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        n_batch = data.ndim - kernel.ndim
        return kernel.reshape((1,) * n_batch + kernel.shape)  # size-1 on the batch axes

    def signal_fft(data: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        return sig.fftconvolve(data, broadcast_kernel(data, kernel), mode="same", axes=list(axes))

    def signal_reflect(data: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        # Signal FFT only zero-pads; emulate a reflect boundary by padding the input ourselves
        # (numpy "symmetric" == ndimage "reflect") and taking the "valid" result (same size).
        pad = [(0, 0)] * data.ndim
        for ax, m in zip(axes, kernel.shape, strict=True):
            pad[ax] = (m - 1 - m // 2, m // 2)  # kernel reach (centre at m // 2)
        padded = np.pad(data, pad, mode="symmetric")
        return sig.fftconvolve(padded, broadcast_kernel(data, kernel), mode="valid", axes=list(axes))

    def make_ndimage(mode) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        if one_d_kernel:
            return lambda data, kernel: ndi.convolve1d(data, kernel, axis=axis, mode=mode, cval=0.0)
        return lambda data, kernel: ndi.convolve(data, kernel, mode=mode, cval=0.0, axes=axes)

    def make_edgeless(mode, *, normalize: bool) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return lambda data, kernel: convolve(data, kernel, axes=axes, mode=mode, normalize=normalize, workers=workers)

    ndimage_constant = make_ndimage("constant")

    def ndimage_normalize(data: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        # Naive normalized conv: zero-pad convolve, divide by the convolved all-ones weight map.
        return ndimage_constant(data, kernel) / ndimage_constant(np.ones_like(data), kernel)

    def signal_fft_normalize(data: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        return signal_fft(data, kernel) / signal_fft(np.ones_like(data), kernel)

    return [
        Method("signal_fft.constant", "signal_fft", "constant", signal_fft),
        Method("signal_fft.reflect", "signal_fft", "reflect", signal_reflect),
        Method("signal_fft.normalize", "signal_fft", "normalize", signal_fft_normalize),
        Method("ndimage.constant", "ndimage", "constant", ndimage_constant),
        Method("ndimage.reflect", "ndimage", "reflect", make_ndimage("reflect")),
        Method("ndimage.normalize", "ndimage", "normalize", ndimage_normalize),
        Method("edgeless.constant", "edgeless", "constant", make_edgeless("constant", normalize=False)),
        Method("edgeless.reflect", "edgeless", "reflect", make_edgeless("reflect", normalize=False)),
        Method("edgeless.normalize", "edgeless", "normalize", make_edgeless("constant", normalize=True)),
    ]
