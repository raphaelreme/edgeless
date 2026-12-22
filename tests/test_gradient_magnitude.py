"""Tests for ``edgeless.filters.gaussian_gradient_magnitude``.

The gradient magnitude is ``sqrt(sum_i (d/dx_i)^2)`` of the Gaussian-smoothed input: for each filtered
axis the order-1 Gaussian derivative (order-0 smoothing on the others), squared, summed, then rooted.
For a plain boundary mode (no border re-weighting) each term is a standard convolution, so it matches
``scipy.ndimage.gaussian_gradient_magnitude`` across modes, dimensions, per-axis sigma and dtypes.
Unlike ``gaussian_laplace`` the square-sum-root is non-linear, so there is no ``separable`` toggle and
no single-convolution path. The border-aware ``mode=None`` path, the small-sigma (radius-0) guard and
the ``output`` destination are covered here too.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.ndimage as ndi

from edgeless import gaussian_filter, gaussian_gradient_magnitude

# Same tolerances as test_match_ndi / test_gaussian / test_uniform / test_laplace.
F64_RTOL, F64_ATOL = 1e-6, 1e-9
F32_RTOL, F32_ATOL = 1e-3, 1e-4

# Every plain (non-'ignore') mode: a standard convolution per term, so it equals ndimage.
PLAIN_MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]


def assert_matches_ndimage(data, sigma, *, mode, cval=0.0, rtol=F64_RTOL, atol=F64_ATOL):
    """A plain mode is a standard convolution per term, so it equals ``ndi.gaussian_gradient_magnitude``.

    Filters every axis (``axes=None``), the case scipy and edgeless agree on exactly.
    """
    result = gaussian_gradient_magnitude(data, sigma, mode=mode, cval=cval)
    expected = ndi.gaussian_gradient_magnitude(data, sigma, mode=mode, cval=cval)
    np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
    return result


# -- scipy parity (all axes) --------------------------------------------------------------------


@pytest.mark.parametrize("mode", PLAIN_MODES)
def test_matches_ndimage_modes(mode):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((30, 31))
    assert_matches_ndimage(data, 2.0, mode=mode, cval=0.4)


@pytest.mark.parametrize(
    "shape",
    [
        (60,),  # 1-D (|first derivative of a Gaussian|)
        (20, 21),  # 2-D
        (8, 9, 10),  # 3-D
    ],
)
def test_matches_ndimage_dims(shape):
    rng = np.random.default_rng(1)
    data = rng.standard_normal(shape)
    assert_matches_ndimage(data, 1.5, mode="reflect")


def test_per_axis_sigma_matches_ndimage():
    """Per-axis (anisotropic) sigma, filtering every axis."""
    rng = np.random.default_rng(2)
    data = rng.standard_normal((10, 20, 20))
    assert_matches_ndimage(data, (1.5, 3.0, 3.0), mode="reflect")


def test_output_is_non_negative():
    """A magnitude is a root of a sum of squares: non-negative everywhere."""
    rng = np.random.default_rng(3)
    data = rng.standard_normal((24, 25))
    result = gaussian_gradient_magnitude(data, 2.0, mode="reflect")
    assert result.min() >= 0.0


# -- axes subset: edgeless leaves other axes untouched (scipy would smooth them) -----------------


def test_axes_subset_matches_ndimage_per_slice():
    """An ``axes`` subset treats the other axes as batch: each slice matches scipy on the subset."""
    rng = np.random.default_rng(4)
    data = rng.standard_normal((4, 20, 21))
    sigma = (2.0, 3.0)
    result = gaussian_gradient_magnitude(data, sigma, mode="reflect", axes=(1, 2))
    for k in range(data.shape[0]):
        expected = ndi.gaussian_gradient_magnitude(data[k], sigma, mode="reflect")
        np.testing.assert_allclose(result[k], expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_unsorted_axes_subset_matches_ndimage_per_slice():
    """Axes order is respected (sigma follows ``axes``); still a batch axis 0."""
    rng = np.random.default_rng(5)
    data = rng.standard_normal((3, 18, 19))
    # axes (2, 1) with sigma (2.0, 3.0) -> axis 2 gets 2.0, axis 1 gets 3.0.
    result = gaussian_gradient_magnitude(data, (2.0, 3.0), mode="reflect", axes=(2, 1))
    for k in range(data.shape[0]):
        expected = ndi.gaussian_gradient_magnitude(data[k], (3.0, 2.0), mode="reflect")
        np.testing.assert_allclose(result[k], expected, rtol=F64_RTOL, atol=F64_ATOL)


# -- per-axis truncate is an edgeless extension (scipy rejects a sequence truncate) --------------


def test_per_axis_truncate_matches_manual_term_sum():
    """Per-axis truncate: pin against the manual square-sum-root of order-1 gaussian_filter passes."""
    rng = np.random.default_rng(6)
    data = rng.standard_normal((24, 25))
    truncate = (3.0, 5.0)
    result = gaussian_gradient_magnitude(data, sigma=2.0, truncate=truncate, mode="reflect")
    expected = np.zeros(data.shape)
    for i in range(2):
        order = [0, 0]
        order[i] = 1
        term = gaussian_filter(data, sigma=2.0, order=order, truncate=truncate, mode="reflect")
        expected += term**2
    expected = np.sqrt(expected)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


# -- border-aware mode=None ----------------------------------------------------------------------


def test_border_aware_mode_none_equals_manual_term_sum():
    """mode=None forwards to gaussian_filter per term, so it equals the summed squared order-1 passes."""
    rng = np.random.default_rng(7)
    data = rng.standard_normal((16, 20, 20))
    sigma = (2.0, 3.0, 3.0)
    expected = np.zeros(data.shape)
    for i in range(3):
        order = [0, 0, 0]
        order[i] = 1
        expected += gaussian_filter(data, sigma=sigma, order=order, mode=None) ** 2
    expected = np.sqrt(expected)
    result = gaussian_gradient_magnitude(data, sigma, mode=None)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_border_aware_matches_scipy_interior_but_differs_at_border():
    """mode=None only changes the borders: the interior still matches scipy's reflect result."""
    rng = np.random.default_rng(8)
    data = rng.standard_normal((40, 40))
    border_aware = gaussian_gradient_magnitude(data, 2.0, mode=None)
    reflect = gaussian_gradient_magnitude(data, 2.0, mode="reflect")
    assert np.isfinite(border_aware).all()
    interior = (slice(12, 28), slice(12, 28))
    expected = ndi.gaussian_gradient_magnitude(data, 2.0)[interior]
    np.testing.assert_allclose(border_aware[interior], expected, rtol=1e-4, atol=1e-4)
    assert not np.allclose(border_aware, reflect)  # the borders differ


# -- dtypes --------------------------------------------------------------------------------------


def test_float32_dtype_preserved():
    rng = np.random.default_rng(9)
    data = rng.standard_normal((40, 40)).astype(np.float32)
    result = gaussian_gradient_magnitude(data, 2.0, mode="reflect")
    assert result.dtype == np.float32
    expected = ndi.gaussian_gradient_magnitude(data.astype(np.float64), 2.0, mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F32_RTOL, atol=F32_ATOL)


def test_integer_input_promoted_to_float():
    """Integer input is promoted to float and compared against a float reference (edgeless is float)."""
    rng = np.random.default_rng(10)
    data = rng.integers(-20, 21, size=(20, 21))
    result = gaussian_gradient_magnitude(data, 2.0, mode="reflect")
    assert result.dtype == np.result_type(data.dtype, np.float32)
    expected = ndi.gaussian_gradient_magnitude(data.astype(np.float64), 2.0, mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


# -- small-sigma (radius-0) guard: sigma must form a first-derivative kernel ----------------------


def test_small_sigma_raises():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="too small"):
        gaussian_gradient_magnitude(data, 0.1, mode="reflect")  # radius int(4*0.1+0.5)=0


def test_sigma_above_floor_is_accepted():
    rng = np.random.default_rng(11)
    data = rng.standard_normal((20, 21))
    gaussian_gradient_magnitude(data, 0.2, mode="reflect")  # radius int(4*0.2+0.5)=1 passes


def test_small_sigma_guard_names_the_axis():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="axis 0"):
        gaussian_gradient_magnitude(data, (0.1, 4.0), mode="reflect")


def test_small_sigma_axis_excluded_via_axes_is_fine():
    """A radius-0 sigma on an axis left out of ``axes`` is irrelevant -- it is not differentiated."""
    rng = np.random.default_rng(12)
    data = rng.standard_normal((20, 21))
    # Axis 0 would fail the guard, but we only gradient-filter axis 1.
    result = gaussian_gradient_magnitude(data, 4.0, mode="reflect", axes=(1,))
    expected = np.abs(gaussian_filter(data, sigma=4.0, order=1, mode="reflect", axes=(1,)))
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


# -- output destination --------------------------------------------------------------------------


def test_output_argument_is_written_and_returned():
    rng = np.random.default_rng(13)
    data = rng.standard_normal((20, 21))
    out = np.full(data.shape, 1e9)  # non-zero sentinel: the body must reset, not accumulate onto it
    result = gaussian_gradient_magnitude(data, 2.0, mode="reflect", output=out)
    assert result is out
    np.testing.assert_allclose(out, gaussian_gradient_magnitude(data, 2.0, mode="reflect"))


def test_output_may_alias_data():
    """``output`` may alias ``data`` (in place): the body reads a private buffer before writing."""
    rng = np.random.default_rng(14)
    data = rng.standard_normal((20, 21))
    reference = gaussian_gradient_magnitude(data, 2.0, mode="reflect")
    work = data.copy()
    result = gaussian_gradient_magnitude(work, 2.0, mode="reflect", output=work)
    assert result is work
    np.testing.assert_allclose(work, reference, rtol=F64_RTOL, atol=F64_ATOL)


def test_output_bad_shape_or_dtype_raises():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="shape"):
        gaussian_gradient_magnitude(data, 2.0, output=np.empty((20, 20)))
    with pytest.raises(ValueError, match="dtype"):
        gaussian_gradient_magnitude(data, 2.0, output=np.empty((20, 21), np.float32))


# -- no invalid_mask: the parameter is absent (a derivative kernel can't be normalized) ----------


def test_no_invalid_mask_parameter():
    data = np.zeros((20, 21))
    mask = np.zeros(data.shape, bool)
    with pytest.raises(TypeError, match="invalid_mask"):
        gaussian_gradient_magnitude(data, 2.0, invalid_mask=mask)  # type: ignore[call-arg]


# -- argument validation -------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [5, -4])
def test_axes_out_of_range_raises(axis):
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="out of bounds"):
        gaussian_gradient_magnitude(data, 2.0, axes=(axis,))


def test_axes_must_be_unique():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="unique"):
        gaussian_gradient_magnitude(data, 2.0, axes=(0, 0))


def test_sigma_sequence_length_mismatch_raises():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="sigma"):
        gaussian_gradient_magnitude(data, (2.0, 2.0), axes=(0, 1, 2))


# -- empty axes: the gradient is empty, so its magnitude is all zeros ----------------------------


def test_empty_axes_returns_zeros():
    rng = np.random.default_rng(15)
    data = rng.standard_normal((20, 21))
    result = gaussian_gradient_magnitude(data, 2.0, axes=())
    assert result.shape == data.shape
    np.testing.assert_array_equal(result, 0.0)
