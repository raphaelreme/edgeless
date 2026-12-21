"""Tests for ``edgeless.filters.gaussian_laplace``.

The Laplacian of Gaussian is ``sum_i d2/dx_i2`` of the Gaussian-smoothed input. For a plain boundary
mode (no border re-weighting) it is a standard convolution, so both implementations -- the default
separable ``d`` order-2 Gaussian filters and the single ``convolve`` with the full LoG kernel
(``separable=False``) -- must match ``scipy.ndimage.gaussian_laplace`` and each other across modes,
dimensions, axes, per-axis sigma and dtypes. The border-aware ``mode=None`` path (separable only),
the small-sigma (DC-leakage) guard, the ``separable=False`` single-plain-mode restriction and the
``output`` destination are covered here too.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.ndimage as ndi

from edgeless import gaussian_filter, gaussian_laplace

# Same tolerances as test_match_ndi / test_gaussian / test_uniform.
F64_RTOL, F64_ATOL = 1e-6, 1e-9
F32_RTOL, F32_ATOL = 1e-3, 1e-4

# Every plain (non-'ignore') mode: a standard convolution, so it equals ndimage.
PLAIN_MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]


def _scipy_axes(axes, ndim):
    """Edgeless filters every axis when ``axes is None``; scipy needs them spelled out."""
    return tuple(range(ndim)) if axes is None else axes


def assert_matches_ndimage(data, sigma, *, mode, cval=0.0, axes=None, separable=True, rtol=F64_RTOL, atol=F64_ATOL):
    """A plain mode is a standard convolution, so it equals ``ndi.gaussian_laplace`` (either path)."""
    result = gaussian_laplace(data, sigma, mode=mode, cval=cval, axes=axes, separable=separable)
    expected = ndi.gaussian_laplace(data, sigma, mode=mode, cval=cval, axes=_scipy_axes(axes, data.ndim))
    np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
    return result


# -- scipy parity (both paths) ------------------------------------------------------------------


@pytest.mark.parametrize("separable", [True, False])
@pytest.mark.parametrize("mode", PLAIN_MODES)
def test_matches_ndimage_modes(mode, separable):
    # cval=0 for 'constant' here: a non-zero cval is not separable for a LoG (the single kernel sums
    # to ~0), so it is tested separately (path A matches scipy; path B rejects it).
    rng = np.random.default_rng(0)
    data = rng.standard_normal((30, 31))
    assert_matches_ndimage(data, 2.0, mode=mode, cval=0.0, separable=separable)


def test_constant_nonzero_cval_matches_ndimage_separable_only():
    """Path A (separable) reproduces scipy's constant+cval LoG; both pad the border separably."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((30, 31))
    assert_matches_ndimage(data, 2.0, mode="constant", cval=0.4, separable=True)


@pytest.mark.parametrize("separable", [True, False])
@pytest.mark.parametrize(
    ("shape", "axes"),
    [
        ((60,), None),  # 1-D (a plain second derivative of a Gaussian)
        ((20, 21), None),  # 2-D
        ((8, 9, 10), None),  # 3-D
        ((8, 9, 10), (1, 2)),  # subset of axes
        ((8, 9, 10), (0,)),  # single axis
        ((8, 9, 10), (2, 0)),  # unsorted subset
    ],
)
def test_matches_ndimage_dims_and_axes(shape, axes, separable):
    rng = np.random.default_rng(1)
    data = rng.standard_normal(shape)
    assert_matches_ndimage(data, 1.5, mode="reflect", axes=axes, separable=separable)


@pytest.mark.parametrize("separable", [True, False])
def test_per_axis_sigma_matches_ndimage(separable):
    """Per-axis (anisotropic) sigma, with an axes subset like the 4-D batched example."""
    rng = np.random.default_rng(2)
    data = rng.standard_normal((3, 10, 20, 20))
    assert_matches_ndimage(data, (1.5, 3.0, 3.0), mode="reflect", axes=(1, 2, 3), separable=separable)


def test_per_axis_truncate_toggle_equivalent():
    """Per-axis truncate is an edgeless extension (scipy rejects a sequence truncate): pin A vs B."""
    rng = np.random.default_rng(3)
    data = rng.standard_normal((24, 25))
    a = gaussian_laplace(data, sigma=2.0, truncate=(3.0, 5.0), mode="reflect", separable=True)
    b = gaussian_laplace(data, sigma=2.0, truncate=(3.0, 5.0), mode="reflect", separable=False)
    np.testing.assert_allclose(a, b, rtol=F64_RTOL, atol=F64_ATOL)


@pytest.mark.parametrize("separable", [True, False])
def test_float32_dtype_preserved(separable):
    rng = np.random.default_rng(4)
    data = rng.standard_normal((40, 40)).astype(np.float32)
    result = gaussian_laplace(data, 2.0, mode="reflect", separable=separable)
    assert result.dtype == np.float32
    expected = ndi.gaussian_laplace(data.astype(np.float64), 2.0, mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F32_RTOL, atol=F32_ATOL)


@pytest.mark.parametrize("separable", [True, False])
def test_integer_input_promoted_to_float(separable):
    """Integer input is promoted to float and compared against a float reference (edgeless is float)."""
    rng = np.random.default_rng(5)
    data = rng.integers(-20, 21, size=(20, 21))
    result = gaussian_laplace(data, 2.0, mode="reflect", separable=separable)
    assert result.dtype == np.result_type(data.dtype, np.float32)
    expected = ndi.gaussian_laplace(data.astype(np.float64), 2.0, mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


# -- the separable toggle is a performance choice: same result for a plain mode ------------------


@pytest.mark.parametrize(
    ("shape", "sigma", "axes"),
    [
        ((48, 49), 2.0, None),
        ((16, 20, 20), (2.0, 3.0, 3.0), None),
        ((3, 16, 20, 20), (2.0, 3.0, 3.0), (1, 2, 3)),
    ],
)
@pytest.mark.parametrize("mode", PLAIN_MODES)
def test_separable_toggle_equivalent(shape, sigma, axes, mode):
    # cval left at 0: 'constant' with a non-zero cval is not separable for a LoG (tested separately).
    rng = np.random.default_rng(6)
    data = rng.standard_normal(shape)
    a = gaussian_laplace(data, sigma, mode=mode, axes=axes, separable=True)
    b = gaussian_laplace(data, sigma, mode=mode, axes=axes, separable=False)
    np.testing.assert_allclose(a, b, rtol=F64_RTOL, atol=F64_ATOL)


# -- border-aware mode=None (separable path only) -----------------------------------------------


def test_border_aware_mode_none_equals_manual_term_sum():
    """mode=None forwards to gaussian_filter per term, so it equals the summed order-2 passes."""
    rng = np.random.default_rng(7)
    data = rng.standard_normal((16, 20, 20))
    sigma = (2.0, 3.0, 3.0)
    expected = np.zeros(data.shape)
    for i in range(3):
        order = [0, 0, 0]
        order[i] = 2
        expected += gaussian_filter(data, sigma=sigma, order=order, mode=None)
    result = gaussian_laplace(data, sigma, mode=None)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_border_aware_matches_scipy_interior_but_differs_at_border():
    """mode=None only changes the borders: the interior still matches scipy's reflect LoG."""
    rng = np.random.default_rng(8)
    data = rng.standard_normal((40, 40))
    border_aware = gaussian_laplace(data, 2.0, mode=None)
    reflect = gaussian_laplace(data, 2.0, mode="reflect")
    assert np.isfinite(border_aware).all()
    interior = (slice(12, 28), slice(12, 28))
    np.testing.assert_allclose(border_aware[interior], ndi.gaussian_laplace(data, 2.0)[interior], rtol=1e-4, atol=1e-4)
    assert not np.allclose(border_aware, reflect)  # the borders differ


# -- separable=False requires a single plain mode -----------------------------------------------


def test_single_rejects_mode_none():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="mode=None"):
        gaussian_laplace(data, 2.0, mode=None, separable=False)


def test_single_rejects_mode_ignore():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="ignore"):
        gaussian_laplace(data, 2.0, mode="ignore", separable=False)


def test_single_rejects_non_uniform_mode():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="one boundary mode"):
        gaussian_laplace(data, 2.0, mode=["reflect", "mirror"], separable=False)


def test_single_rejects_non_uniform_cval():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="one cval"):
        gaussian_laplace(data, 2.0, mode="constant", cval=(0.3, 0.7), separable=False)


def test_single_rejects_constant_with_nonzero_cval():
    """The single LoG kernel sums to ~0, so a constant cval border is not reproducible this way."""
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="constant"):
        gaussian_laplace(data, 2.0, mode="constant", cval=0.4, separable=False)
    # cval=0 (zero padding) is fine.
    gaussian_laplace(data, 2.0, mode="constant", cval=0.0, separable=False)


def test_single_accepts_uniform_mode_sequence():
    """A uniform (all-equal) mode sequence collapses to a single mode and is accepted."""
    rng = np.random.default_rng(9)
    data = rng.standard_normal((24, 25))
    result = gaussian_laplace(data, 2.0, mode=["reflect", "reflect"], separable=False)
    np.testing.assert_allclose(result, ndi.gaussian_laplace(data, 2.0, mode="reflect"), rtol=F64_RTOL, atol=F64_ATOL)


# -- small-sigma (DC-leakage) guard: sigma must be large enough for a real derivative kernel -----


@pytest.mark.parametrize("separable", [True, False])
def test_small_sigma_raises(separable):
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="too small"):
        gaussian_laplace(data, 0.3, mode="reflect", separable=separable)


@pytest.mark.parametrize("separable", [True, False])
def test_sigma_above_floor_is_accepted(separable):
    rng = np.random.default_rng(10)
    data = rng.standard_normal((20, 21))
    gaussian_laplace(data, 0.6, mode="reflect", separable=separable)  # ~0.5 floor: 0.6 passes


def test_small_sigma_guard_names_the_axis():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="axis 0"):
        gaussian_laplace(data, (0.3, 4.0), mode="reflect")


def test_small_sigma_axis_excluded_via_axes_is_fine():
    """A near-zero sigma on an axis left out of ``axes`` is irrelevant -- it is not differentiated."""
    rng = np.random.default_rng(11)
    data = rng.standard_normal((20, 21))
    # Axis 0 would fail the guard, but we only Laplace-filter axis 1.
    result = gaussian_laplace(data, 4.0, mode="reflect", axes=(1,))
    expected = ndi.gaussian_laplace(data, 4.0, mode="reflect", axes=(1,))
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


# -- output destination -------------------------------------------------------------------------


@pytest.mark.parametrize("separable", [True, False])
def test_output_argument_is_written_and_returned(separable):
    rng = np.random.default_rng(12)
    data = rng.standard_normal((20, 21))
    out = np.full(data.shape, 1e9)  # non-zero sentinel: the separable path must reset, not accumulate onto it
    result = gaussian_laplace(data, 2.0, mode="reflect", output=out, separable=separable)
    assert result is out
    np.testing.assert_allclose(out, gaussian_laplace(data, 2.0, mode="reflect", separable=separable))


@pytest.mark.parametrize("separable", [True, False])
def test_output_may_alias_data(separable):
    """``output`` may alias ``data`` (in place): both paths read a private buffer before writing."""
    rng = np.random.default_rng(13)
    data = rng.standard_normal((20, 21))
    reference = gaussian_laplace(data, 2.0, mode="reflect", separable=separable)
    work = data.copy()
    result = gaussian_laplace(work, 2.0, mode="reflect", output=work, separable=separable)
    assert result is work
    np.testing.assert_allclose(work, reference, rtol=F64_RTOL, atol=F64_ATOL)


def test_output_bad_shape_or_dtype_raises():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="shape"):
        gaussian_laplace(data, 2.0, output=np.empty((20, 20)))
    with pytest.raises(ValueError, match="dtype"):
        gaussian_laplace(data, 2.0, output=np.empty((20, 21), np.float32))


# -- no invalid_mask: the parameter is absent (a derivative kernel can't be normalized) ----------


def test_no_invalid_mask_parameter():
    data = np.zeros((20, 21))
    mask = np.zeros(data.shape, bool)
    with pytest.raises(TypeError, match="invalid_mask"):
        gaussian_laplace(data, 2.0, invalid_mask=mask)  # type: ignore[call-arg]


# -- argument validation ------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [5, -4])
def test_axes_out_of_range_raises(axis):
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="out of bounds"):
        gaussian_laplace(data, 2.0, axes=(axis,))


def test_axes_must_be_unique():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="unique"):
        gaussian_laplace(data, 2.0, axes=(0, 0))


def test_sigma_sequence_length_mismatch_raises():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="sigma"):
        gaussian_laplace(data, (2.0, 2.0), axes=(0, 1, 2))


# -- empty axes: the Laplacian is the empty sum (all zeros), both paths --------------------------


@pytest.mark.parametrize("separable", [True, False])
def test_empty_axes_returns_zeros(separable):
    rng = np.random.default_rng(14)
    data = rng.standard_normal((20, 21))
    result = gaussian_laplace(data, 2.0, axes=(), separable=separable)
    assert result.shape == data.shape
    np.testing.assert_array_equal(result, 0.0)
