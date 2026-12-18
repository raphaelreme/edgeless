"""Per-block computation: numerator, optional denominator and the masked normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from edgeless._fft_plan import _FFTPlan
    from edgeless._precompute import _BorderCorrections


@dataclass(frozen=True)
class _Problem:
    """Read-only inputs shared by every block (and every block thread)."""

    data_view: np.ndarray  # (*batch_shape, *conv_shape)
    output_view: np.ndarray  # (*batch_shape, *conv_shape), written block by block
    invalid_view: np.ndarray | None
    kernel_spectrum: np.ndarray
    corrections: _BorderCorrections
    weight_threshold: float
    normalize: bool


def _convolve_block(problem: _Problem, plan: _FFTPlan, block: tuple[int | slice, ...], count: int) -> None:
    """Convolve one block of batch slices and write it into ``problem.output_view``.

    Blocks are disjoint, so block threads write to different parts of the output.
    """
    corrections = problem.corrections
    chunk_out = problem.output_view[block]
    chunk_invalid = None if problem.invalid_view is None else problem.invalid_view[block]

    # Numerator: conv(data * valid, kernel) (+ cval * weight outside).
    # `convolve` returns a view into a fresh array: it can be modified in place,
    # and the final operation writes straight into `chunk_out` (no extra copy).
    plan.load(problem.data_view[block], count, zero_where=chunk_invalid)
    numerator = plan.convolve(problem.kernel_spectrum, count)

    if corrections.cval_term is not None:
        np.add(numerator, corrections.cval_term, out=numerator)

    if not problem.normalize:
        chunk_out[...] = numerator
    elif chunk_invalid is None:
        # Set by _border_corrections whenever normalize=True and there is no mask
        assert corrections.inverse_weights is not None  # noqa: S101

        np.multiply(numerator, corrections.inverse_weights, out=chunk_out)
    else:
        # Denominator: conv(valid, kernel) (+ weight outside); the numerator is kept
        plan.load(1.0, count, zero_where=chunk_invalid)
        weights = plan.convolve(problem.kernel_spectrum, count)
        if corrections.outside_weights is not None:
            np.add(weights, corrections.outside_weights, out=weights)

        # We have an invalid mask
        assert plan.scratch_mask is not None  # noqa: S101

        _divide_by_weights(numerator, weights, chunk_out, problem.weight_threshold, plan.scratch_mask[:count])


def _divide_by_weights(
    values: np.ndarray, weights: np.ndarray, out: np.ndarray, threshold: float, too_small: np.ndarray
) -> None:
    """``out = values / weights``; NaN where ``|weights| <= threshold``.

    ``weights`` is a view of a temporary FFT result and is overwritten.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(values, weights, out=out)
    np.abs(weights, out=weights)
    np.less_equal(weights, threshold, out=too_small)
    np.copyto(out, np.nan, where=too_small)
