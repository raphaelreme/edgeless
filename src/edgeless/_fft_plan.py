"""FFT plan: the padded input buffer and the forward/backward transforms, reused per block."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.fft as sfft

from edgeless._extension import _extension_copies

if TYPE_CHECKING:
    from types import EllipsisType

    from edgeless._modes import PaddingMode


@dataclass
class _FFTPlan:
    """Padded input buffer and FFT settings reused for every block of one thread.

    Created once per block thread of a `convolve` call, for blocks of shape
    ``block_shape`` (the batch slices convolved together). One block goes through:

    1. `load`: the data goes into ``padded_input[..., window]`` (0 where invalid),
       then `_extend` writes the boundary extension of the mode into the padding.
    2. `convolve`: ``rfftn`` -> ``*= kernel_spectrum`` -> ``irfftn``, and returns
       the window of the result (a view into a fresh array owned by the caller).

    Attributes:
        padded_input: (*block_shape, *padded_shape) real array. Data in the
            window, padding around it (zeros for 'ignore' / 'constant', mode extension
            otherwise). Allocated once: the zero padding is written only at
            creation.
        padded_shape: FFT length per convolved axis.
        workers: scipy.fft threads (the cores left over by the block threads).
        window: slices ``[0, n)`` of each padded axis: where the data / result sit.
        scratch_mask: (*block_shape, *conv_shape) bool, only with a mask: marks
            outputs whose weight is ~0 (set to NaN) without allocating.
        extension: per convolved axis, (destination, source) slice pairs that
            fill the padding for 'reflect' / 'mirror' / 'nearest'; empty otherwise.
    """

    padded_input: np.ndarray
    padded_shape: tuple[int, ...]
    workers: int
    window: tuple[slice, ...]
    scratch_mask: np.ndarray | None
    extension: list[list[tuple[slice, slice]]]

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        block_shape: tuple[int, ...],
        conv_shape: tuple[int, ...],
        padded_shape: tuple[int, ...],
        kernel_shape: tuple[int, ...],
        *,
        mode: PaddingMode,
        dtype: np.dtype,
        workers: int,
        origins: tuple[int, ...],
        with_scratch_mask: bool = False,
    ) -> _FFTPlan:
        padded_input = np.zeros((*block_shape, *padded_shape), dtype)
        scratch = np.empty((*block_shape, *conv_shape), bool) if with_scratch_mask else None
        window = tuple(slice(0, n) for n in conv_shape)

        extension = []
        if mode in ("reflect", "mirror", "nearest"):
            extension = [
                _extension_copies(n, L, m, mode, origin)
                for n, L, m, origin in zip(conv_shape, padded_shape, kernel_shape, origins, strict=True)
            ]

        return cls(padded_input, padded_shape, workers, window, scratch, extension)

    @property
    def fft_axes(self) -> tuple[int, ...]:
        return tuple(range(-len(self.padded_shape), 0))

    def _window_view(self, buffer: np.ndarray, count: int) -> np.ndarray:
        """First ``count`` entries (along the split axis) of a padded buffer, restricted to the data window."""
        index: tuple[slice | EllipsisType, ...] = (slice(0, count), Ellipsis, *self.window)
        return buffer[index]

    def load(self, values: np.ndarray | float, count: int, zero_where: np.ndarray | None = None) -> None:
        """Write ``values`` (array or scalar) into the data window.

        0 where ``zero_where``, then fill the boundary extension of the mode.
        """
        target = self._window_view(self.padded_input, count)
        target[...] = values
        if zero_where is not None:
            np.copyto(target, 0, where=zero_where)
        self._extend(count)

    def _extend(self, count: int) -> None:
        """Fill the extension axis by axis.

        Later axes copy the already extended earlier ones, which fills the corners, like np.pad.
        """
        blocks = self.padded_input[:count]
        n_axes = len(self.window)
        for d, copies in enumerate(self.extension):
            trailing = (slice(None),) * (n_axes - 1 - d)
            for dst, src in copies:
                index_src: tuple[slice | EllipsisType, ...] = (Ellipsis, src, *trailing)
                index_dst: tuple[slice | EllipsisType, ...] = (Ellipsis, dst, *trailing)
                blocks[index_dst] = blocks[index_src]

    def convolve(self, kernel_spectrum: np.ndarray, count: int) -> np.ndarray:
        """Convolve the first ``count`` loaded entries; returns the window of the result.

        Only the loaded entries are transformed (no work on stale slices of a
        partial last block). ``norm="forward"`` leaves the inverse unscaled:
        the 1/N is folded into the kernel spectrum.
        """
        spectrum = sfft.rfftn(self.padded_input[:count], axes=self.fft_axes, workers=self.workers)
        np.multiply(spectrum, kernel_spectrum, out=spectrum)
        result = sfft.irfftn(
            spectrum, s=self.padded_shape, axes=self.fft_axes, workers=self.workers, norm="forward", overwrite_x=True
        )
        return self._window_view(result, count)
