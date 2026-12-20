"""Tests for ``edgeless.separable.uniform_filter``.

A non-``'ignore'`` mode with no mask is a plain correlation, so it must match
``scipy.ndimage.uniform_filter`` (same box kernel, same boundary modes) across sizes (odd *and*
even, whose centring differs by a sample), modes, axes, per-axis parameters and dtypes. The default
``mode='ignore'`` path is pinned against the manual ndimage zero-pad normalization
(``corr(data) / corr(ones)``), which it equals by construction with no invalid samples. The
mask-forces-normalize behavior and the ``output`` destination argument are covered here too.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.ndimage as ndi

from edgeless import correlate, uniform_filter
from edgeless.separable import _uniform_kernel1d

# Same tolerances as test_match_ndi / test_gaussian.
F64_RTOL, F64_ATOL = 1e-6, 1e-9
F32_RTOL, F32_ATOL = 1e-3, 1e-4

ALL_MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]
# Odd and even sizes: even boxes are recentred (an origin shift), so both parities must be checked.
SIZES = [1, 2, 3, 4, 5, 6]


def _scipy_axes(axes, ndim):
    """Edgeless filters every axis when ``axes is None``; scipy needs them spelled out."""
    return tuple(range(ndim)) if axes is None else axes


def assert_matches_ndimage(data, size, *, mode="reflect", cval=0.0, axes=None, rtol=F64_RTOL, atol=F64_ATOL):
    """A non-'ignore' mode with no mask is a plain correlation, so it equals ``ndi.uniform_filter``."""
    result = uniform_filter(data, size, mode=mode, cval=cval, axes=axes)
    expected = ndi.uniform_filter(data, size=size, mode=mode, cval=cval, axes=_scipy_axes(axes, data.ndim))
    np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
    return result


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("size", SIZES)
def test_matches_ndimage_modes_and_sizes(mode, size):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((30, 31))
    cval = 0.4 if mode == "constant" else 0.0
    assert_matches_ndimage(data, size, mode=mode, cval=cval)


@pytest.mark.parametrize(
    ("shape", "axes"),
    [
        ((60,), None),  # 1-D
        ((20, 21), None),  # 2-D
        ((8, 9, 10), None),  # 3-D
        ((8, 9, 10), (1, 2)),  # subset of axes
        ((8, 9, 10), (0,)),  # single axis
        ((8, 9, 10), (2, 0)),  # unsorted subset
    ],
)
def test_matches_ndimage_dims_and_axes(shape, axes):
    rng = np.random.default_rng(1)
    data = rng.standard_normal(shape)
    assert_matches_ndimage(data, 3, mode="reflect", axes=axes)


def test_per_axis_size_matches_ndimage():
    """Per-axis size (incl. an even one) equals ndimage with size 1 on the unfiltered axis."""
    rng = np.random.default_rng(2)
    data = rng.standard_normal((6, 20, 21))
    result = uniform_filter(data, size=(4, 5), mode="reflect", axes=(1, 2))
    expected = ndi.uniform_filter(data, size=(1, 4, 5), mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_per_axis_size_distinct_matches_ndimage_1d():
    """Distinct per-axis size equals ndimage's 1-D uniform filter applied axis by axis.

    scipy's ``uniform_filter`` already takes a per-axis ``size``, so this also cross-checks against
    the 1-D ``uniform_filter1d`` composition (an independent reference) for an even/odd mix.
    """
    rng = np.random.default_rng(3)
    data = rng.standard_normal((30, 31))
    result = uniform_filter(data, size=(4, 5), mode="reflect")
    expected = ndi.uniform_filter1d(data, 4, axis=0, mode="reflect")
    expected = ndi.uniform_filter1d(expected, 5, axis=1, mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_default_size_is_three():
    rng = np.random.default_rng(4)
    data = rng.standard_normal((20, 21))
    np.testing.assert_allclose(
        uniform_filter(data, mode="reflect"),
        ndi.uniform_filter(data, 3, mode="reflect"),
        rtol=F64_RTOL,
        atol=F64_ATOL,
    )


def test_float32_dtype_preserved():
    rng = np.random.default_rng(5)
    data = rng.standard_normal((40, 40)).astype(np.float32)
    result = uniform_filter(data, 5, mode="reflect")
    assert result.dtype == np.float32

    expected = ndi.uniform_filter(data.astype(np.float64), 5, mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F32_RTOL, atol=F32_ATOL)


def test_integer_input_promoted_to_float():
    """Integer input is promoted to float and equals the float filter (edgeless always computes in float)."""
    rng = np.random.default_rng(6)
    data = rng.integers(-20, 21, size=(20, 21))
    result = uniform_filter(data, 4, mode="reflect")

    assert result.dtype == np.result_type(data.dtype, np.float32)
    expected = ndi.uniform_filter(data.astype(np.float64), 4, mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


@pytest.mark.parametrize("shape", [(60,), (20, 21), (8, 9, 10)])
def test_ignore_normalize_matches_ndimage_manual(shape):
    """Default mode ('ignore', normalized), no mask == manual ndimage zero-pad normalization."""
    rng = np.random.default_rng(7)
    data = rng.standard_normal(shape)
    size = 5

    numerator = ndi.uniform_filter(data, size, mode="constant", cval=0.0, axes=tuple(range(data.ndim)))
    weights = ndi.uniform_filter(np.ones_like(data), size, mode="constant", cval=0.0, axes=tuple(range(data.ndim)))
    expected = numerator / weights

    result = uniform_filter(data, size)  # default mode 'ignore', normalized
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_ignore_normalize_reweights_borders():
    """A positive signal stays >= its min: borders are re-weighted, not darkened towards 0."""
    rng = np.random.default_rng(8)
    data = 1.0 + rng.random((48, 48))
    result = uniform_filter(data, 7)  # default mode='ignore', normalize=True
    assert result.min() > 1.0


def test_default_mode_is_ignore():
    """The default mode is 'ignore' (border re-weighting) on every axis."""
    rng = np.random.default_rng(9)
    data = rng.standard_normal((24, 25))
    default = uniform_filter(data, size=(4, 5))
    explicit = uniform_filter(data, size=(4, 5), mode=("ignore", "ignore"))
    np.testing.assert_allclose(default, explicit, rtol=F64_RTOL, atol=F64_ATOL)


def test_size_one_axis_is_identity():
    rng = np.random.default_rng(10)
    data = rng.standard_normal((20, 21))
    # Only axis 1 is filtered; axis 0 (size 1) is skipped.
    result = uniform_filter(data, size=(1, 4), mode="reflect")
    expected = ndi.uniform_filter(data, size=(1, 4), mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_all_size_one_returns_copy():
    rng = np.random.default_rng(11)
    data = rng.standard_normal((20, 21))
    result = uniform_filter(data, size=1)
    np.testing.assert_allclose(result, data)
    assert result.dtype == np.float64


def test_output_argument_is_written_and_returned():
    rng = np.random.default_rng(12)
    data = rng.standard_normal((20, 21))
    out = np.empty(data.shape, np.float64)
    result = uniform_filter(data, 4, mode="reflect", output=out)
    assert result is out
    np.testing.assert_allclose(out, uniform_filter(data, 4, mode="reflect"))


def test_output_bad_shape_or_dtype_raises():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="shape"):
        uniform_filter(data, 3, output=np.empty((20, 20)))
    with pytest.raises(ValueError, match="dtype"):
        uniform_filter(data, 3, output=np.empty((20, 21), np.float32))


@pytest.mark.parametrize("axis", [5, -4])
def test_axes_out_of_range_raises(axis):
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="out of bounds"):
        uniform_filter(data, 3, axes=(axis,))


def test_axes_must_be_unique():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="unique"):
        uniform_filter(data, 3, axes=(0, 0))


def test_size_sequence_length_mismatch_raises():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="size"):
        uniform_filter(data, size=(3, 3), axes=(0, 1, 2))


@pytest.mark.parametrize("size", [0, -1, 2.5])
def test_non_positive_integer_size_raises(size):
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="positive integer"):
        uniform_filter(data, size)


@pytest.mark.parametrize("size", [0, -1])
def test_uniform_kernel1d_rejects_non_positive_size(size):
    """``_uniform_kernel1d`` guards ``size < 1`` directly (uniform_filter's own check shields it)."""
    with pytest.raises(ValueError, match="positive integer"):
        _uniform_kernel1d(size)


# -- invalid_mask: separable numerator/weights, divided once (any axis count, per-axis modes) ---


def _uk(size):
    """The same 1-D box kernel uniform_filter builds, for the correlate reference."""
    return _uniform_kernel1d(size)


def test_mask_multi_axis_matches_exact_nd():
    """A mask over >1 filtered axis stays separable and equals the exact N-D outer-product convolution."""
    rng = np.random.default_rng(20)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[20, 20] = True
    mask[5:8, 30:33] = True

    kernel = np.outer(_uk(4), _uk(5))
    expected = correlate(data, kernel, axes=(0, 1), mode="ignore", normalize=True, invalid_mask=mask)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no fallback: the separable masked path must not warn
        result = uniform_filter(data, (4, 5), invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


@pytest.mark.parametrize(("mode", "cval"), [("reflect", 0.0), ("constant", 0.7)])
def test_mask_multi_axis_non_ignore_mode_matches_exact_nd(mode, cval):
    """A multi-axis mask in a non-'ignore' uniform mode also equals the exact N-D convolution.

    The box sums to 1, so 'constant' with a non-zero cval stays separable against the single N-D
    normalized convolution.
    """
    rng = np.random.default_rng(26)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[20, 20] = True
    mask[5:8, 30:33] = True

    kernel = np.outer(_uk(4), _uk(5))
    expected = correlate(data, kernel, axes=(0, 1), mode=mode, cval=cval, normalize=True, invalid_mask=mask)
    result = uniform_filter(data, (4, 5), mode=mode, cval=cval, invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_single_axis_is_exact_and_silent():
    """A single filtered axis handles the mask exactly with one 1-D pass: no fallback, no warning."""
    rng = np.random.default_rng(21)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[:, 30:33] = True

    expected = correlate(data, _uk(5), axes=(1,), mode="ignore", normalize=True, invalid_mask=mask)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        result = uniform_filter(data, 5, axes=(1,), invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_forces_normalize_in_non_ignore_mode():
    """A mask turns normalization on even for a non-'ignore' mode, so holes are re-weighted."""
    rng = np.random.default_rng(24)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[:, 30:33] = True

    # mode='reflect' + mask -> normalized (conv(data, k) / conv(valid, k)), not plain.
    expected = correlate(data, _uk(5), axes=(1,), mode="reflect", normalize=True, invalid_mask=mask)
    result = uniform_filter(data, 5, axes=(1,), mode="reflect", invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_fills_nan_holes():
    rng = np.random.default_rng(22)
    data = 1.0 + rng.random((40, 40))
    data[18:22, 18:22] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the separable masked path must not warn
        result = uniform_filter(data, (7, 7), invalid_mask=np.isnan(data))
    assert np.isfinite(result).all()  # holes filled from valid neighbours


def test_all_false_mask_equivalent_to_no_mask():
    rng = np.random.default_rng(23)
    data = rng.standard_normal((30, 31))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an all-False mask is dropped: no fallback, no warning
        result = uniform_filter(data, (4, 5), invalid_mask=np.zeros(data.shape, bool))
    np.testing.assert_allclose(result, uniform_filter(data, (4, 5)))


# -- per-axis cval ------------------------------------------------------------------------------


def test_per_axis_cval_uniform_matches_scalar_and_ndimage():
    """A uniform per-axis ``cval`` equals the scalar form and matches ndimage's scalar ``cval``."""
    rng = np.random.default_rng(30)
    data = rng.standard_normal((20, 21))
    seq = uniform_filter(data, 4, mode="constant", cval=(0.7, 0.7))
    scalar = uniform_filter(data, 4, mode="constant", cval=0.7)
    np.testing.assert_allclose(seq, scalar, rtol=F64_RTOL, atol=F64_ATOL)
    expected = ndi.uniform_filter(data, 4, mode="constant", cval=0.7)
    np.testing.assert_allclose(seq, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_per_axis_cval_with_mask_uniform_matches_scalar():
    """In the masked path too, a uniform per-axis ``cval`` reduces to the scalar form."""
    rng = np.random.default_rng(32)
    data = rng.standard_normal((30, 31))
    mask = np.zeros(data.shape, bool)
    mask[10, 10] = True
    mask[20:23, 5:8] = True
    seq = uniform_filter(data, (4, 5), mode="constant", cval=(0.7, 0.7), invalid_mask=mask)
    scalar = uniform_filter(data, (4, 5), mode="constant", cval=0.7, invalid_mask=mask)
    np.testing.assert_allclose(seq, scalar, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_cval_sequence_length_mismatch_raises():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="cval"):
        uniform_filter(data, 3, cval=(0.0, 1.0), axes=(0, 1, 2))
