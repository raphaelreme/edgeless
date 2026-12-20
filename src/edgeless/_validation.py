"""Input validation and small input-preparation helpers for :func:`edgeless.convolve.convolve`."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

from edgeless._modes import _MODE_ALIASES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from edgeless._modes import PaddingMode


def _validate_kernel_and_axes(
    data: np.ndarray, kernel: np.ndarray, axes: tuple[int, ...] | None, origin: int | Sequence[int]
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """Check kernel/axes/origin, normalize negative axes, squeeze size-1 kernel axes (and their origin)."""
    if np.iscomplexobj(data) or np.iscomplexobj(kernel):
        raise TypeError("Only real data and kernel are supported")

    kernel = kernel.astype(np.float64)
    if kernel.ndim > data.ndim:
        raise ValueError("`kernel.ndim` must be <= `input.ndim`")

    if axes is None:
        axes = tuple(range(-kernel.ndim, 0))

    if len(axes) != kernel.ndim:
        raise ValueError(f"len(axes)={len(axes)} must equal kernel.ndim={kernel.ndim}")

    axes = tuple(axis % data.ndim for axis in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("Axes must be unique")

    origins = _validate_origin(origin, kernel.shape)

    # Remove axes of size 1 (and their origin, necessarily 0: a size-1 axis has range [0, 0])
    kept = [d for d, size in enumerate(kernel.shape) if size != 1]
    axes = tuple(axes[d] for d in kept)
    origins = tuple(origins[d] for d in kept)
    return kernel.squeeze(), axes, origins


def _validate_origin(origin: int | Sequence[int], kernel_shape: tuple[int, ...]) -> tuple[int, ...]:
    """Per-axis integer origin in ndimage's range ``-(m // 2) <= origin <= (m - 1) // 2``.

    A scalar applies to every axis. The range keeps the shifted centre ``m // 2 + origin`` inside
    ``[0, m - 1]``, so the kernel reaches stay non-negative (see :func:`edgeless._geometry._kernel_reach`).
    """
    ndim = len(kernel_shape)
    if isinstance(origin, Iterable) and not isinstance(origin, str):
        origins = list(origin)
        if len(origins) != ndim:
            raise ValueError(f"`origin` must be an int or a sequence of length {ndim}, got length {len(origins)}")
    else:
        origins = [origin] * ndim

    checked = []
    for o, m in zip(origins, kernel_shape, strict=True):
        if not isinstance(o, (int, np.integer)):
            raise TypeError(f"`origin` must be integer(s), got {o!r}")

        value = int(o)
        lo, hi = -(m // 2), (m - 1) // 2
        if not lo <= value <= hi:
            raise ValueError(
                f"`origin` {value} is out of range for a kernel of size {m}: must satisfy {lo} <= origin <= {hi}"
            )

        checked.append(value)
    return tuple(checked)


def _validate_mode(mode: PaddingMode) -> PaddingMode:
    """The mode should be a PaddingMode."""
    try:
        return _MODE_ALIASES[mode]
    except KeyError:
        raise ValueError(f"mode must be one of {sorted(_MODE_ALIASES)}, got {mode!r}") from None


def _validate_cval(cval: float) -> float:
    """``cval`` must be finite: NaN/inf times a zero outside weight would spread everywhere."""
    cval = float(cval)
    if not np.isfinite(cval):
        raise ValueError(f"`cval` must be finite, got {cval}; for an unknown outside, use mode='ignore'")
    return cval


def _validate_invalid_mask(mask: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray | None:
    """The invalid_mask should broadcast to the data shape. Ignored if empty."""
    if mask is None:
        return None
    mask = np.asarray(mask, dtype=bool)

    if not mask.any():
        return None

    try:
        return np.broadcast_to(mask, shape)
    except ValueError:
        raise ValueError(f"`invalid_mask` of shape {mask.shape} does not broadcast to {shape}") from None


def _check_kernel_for_normalization(kernel: np.ndarray, weight_rtol: float, *, normalize=True) -> float:
    """Normalization divides by local sums of the kernel weights.

    * A total sum at the round-off level would make every output pure noise.
      So returns a weight threshold that will convert noise outputs to NaNs.
    * With negative weights, local sums (at borders or around invalid samples)
      can come arbitrarily close to 0 even when the total does not, and the
      division then amplifies the data and the round-off without bound.
      Normalized convolution is meant for non-negative kernels.
      Raises if the sum is close to 0.0.
    """
    sum_abs = float(np.abs(kernel).sum())
    weight_threshold = weight_rtol * sum_abs

    if not normalize:  # Not an issue
        return weight_threshold

    abs_sum = np.abs(kernel.sum())

    if abs_sum <= sum_abs * 1e-2:  # Probably a derivative filter
        raise ValueError(
            "`kernel` sums to ~0, like a derivative filter: "
            "normalized convolution assumes a weighted-average (non-negative) kernel"
        )

    if np.any(kernel < 0):
        warnings.warn(
            "`normalize=True` with negative kernel weights: local weight sums can "
            "approach 0 at borders or around invalid samples, which amplifies "
            "the output there. Normalized convolution assumes a non-negative kernel.",
            stacklevel=3,
        )

    return weight_threshold


def _validate_output(output: np.ndarray | None, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """Allocate the output, or check a user-provided one has the right shape and dtype.

    The destination may alias ``data`` (in-place convolution), so no copy is made here.
    """
    if output is None:
        return np.empty(shape, dtype)

    if output.shape != shape:
        raise ValueError(f"`output` of shape {output.shape} must match the data shape {shape}")

    if output.dtype != dtype:
        raise ValueError(f"`output` must have dtype {dtype}, got {output.dtype}")

    return output


def _convolve_with_scalar(
    data: np.ndarray,
    value: float,
    invalid: np.ndarray | None,
    dtype: np.dtype,
    *,
    normalize: bool,
    output: np.ndarray | None = None,
) -> np.ndarray:
    """Kernel of size 1 on every axis: a plain scaling (or the identity if normalized).

    NaNs/0 for invalid pixels depending on `normalize`. Writes into ``output`` when
    given (it may alias ``data``), so the destination is always filled.
    """
    if output is None:
        output = data.astype(dtype, copy=True) if normalize else (data * value).astype(dtype, copy=False)
    elif normalize:
        np.copyto(output, data)  # identity (casts to the output dtype)
    else:
        np.multiply(data, value, out=output)

    if invalid is not None:
        np.copyto(output, np.nan if normalize else 0, where=invalid)

    return output


def _move_axes_last(array: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    """View of ``array`` with ``axes`` moved to the end, in the given order."""
    n = len(axes)
    return np.moveaxis(array, axes, tuple(range(array.ndim - n, array.ndim)))
