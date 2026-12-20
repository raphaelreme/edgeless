"""Unit tests for :func:`edgeless.convolve.convolve` and its private pipeline helpers.

``test_match_ndi.py`` pins the plain path against ``scipy.ndimage.convolve`` and deliberately
leaves out the edgeless-specific numerics (its own docstring). This file fills that gap: it
exercises the argument validation and the warnings, the scalar fast path, the normalization and
invalid-mask numerics (against manual ``ndimage`` references, since scipy has no equivalent), the
``weight_rtol`` NaN threshold, and the private helpers of each stage (``_geometry`` FFT sizing,
``_extension`` boundary tables, ``_precompute`` border weights, ``_chunking`` block tiling). The
aim is to pin the behaviour documented in the public docstrings and to cover the edge/validation
branches the equivalence tests cannot reach.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.fft as sfft
import scipy.ndimage as ndi

from edgeless._chunking import _iter_blocks
from edgeless._extension import _slice_pair, _source_indices
from edgeless._geometry import _kernel_reach, _padded_shape, _spectrum_shape
from edgeless._precompute import _overlap_sum
from edgeless._validation import _convolve_with_scalar
from edgeless.convolve import convolve

F64_RTOL, F64_ATOL = 1e-6, 1e-9
F32_RTOL, F32_ATOL = 1e-3, 1e-4

ALL_MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]


def make_arrays(data_shape, kernel_shape, *, seed=0):
    """Reproducible random float64 data and kernel of the requested shapes."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(data_shape), rng.standard_normal(kernel_shape)


# -- Validation errors & warnings -----------------------------------------------------------


def test_complex_data_raises():
    with pytest.raises(TypeError, match="real data and kernel"):
        convolve(np.ones(5, complex), np.ones(3))


def test_complex_kernel_raises():
    with pytest.raises(TypeError, match="real data and kernel"):
        convolve(np.ones(5), np.ones(3, complex))


def test_kernel_more_dims_than_data_raises():
    with pytest.raises(ValueError, match="ndim"):
        convolve(np.ones(5), np.ones((3, 3)))


def test_axes_length_mismatch_raises():
    # kernel is 1-D (ndim 1) but two axes are given.
    with pytest.raises(ValueError, match="must equal kernel"):
        convolve(np.ones((5, 6)), np.ones(3), axes=(0, 1))


def test_axes_not_unique_raises():
    with pytest.raises(ValueError, match="unique"):
        convolve(np.ones((5, 6)), np.ones((3, 3)), axes=(0, 0))


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode must be one of"):
        convolve(np.ones((5, 6)), np.ones((3, 3)), mode="banana")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("alias", "base"), [("grid-wrap", "wrap"), ("grid-mirror", "reflect"), ("grid-constant", "constant")]
)
def test_grid_aliases_accepted(alias, base):
    """The ndimage ``grid-*`` aliases map to their base mode (see ``_modes._MODE_ALIASES``)."""
    data, kernel = make_arrays((7, 8), (3, 4))
    np.testing.assert_allclose(
        convolve(data, kernel, mode=alias), convolve(data, kernel, mode=base), rtol=F64_RTOL, atol=F64_ATOL
    )


@pytest.mark.parametrize("cval", [np.nan, np.inf, -np.inf])
def test_non_finite_cval_raises(cval):
    with pytest.raises(ValueError, match="finite"):
        convolve(np.ones((5, 6)), np.ones((3, 3)), mode="constant", cval=cval)


def test_invalid_mask_wrong_shape_raises():
    data = np.ones((4, 5))
    # A non-all-False mask (so it is not dropped) whose shape does not broadcast to (4, 5).
    with pytest.raises(ValueError, match="broadcast"):
        convolve(data, np.ones((3, 3)), invalid_mask=np.ones(3, bool), normalize=True)


def test_invalid_mask_broadcasts_to_data_shape():
    """A mask broadcastable to ``data.shape`` (e.g. a single row) equals the expanded mask."""
    data = make_arrays((6, 7), (1,))[0]
    kernel = np.random.default_rng(100).random((3, 3))  # non-negative: normalize without warning
    row = np.zeros((1, 7), bool)
    row[0, 2:5] = True
    got = convolve(data, kernel, mode="ignore", normalize=True, invalid_mask=row)
    expanded = np.broadcast_to(row, data.shape).copy()
    exp = convolve(data, kernel, mode="ignore", normalize=True, invalid_mask=expanded)
    np.testing.assert_allclose(got, exp, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_all_false_mask_is_dropped():
    """An all-False mask is treated as no mask: no warning, identical result."""
    data, kernel = make_arrays((8, 9), (3, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a dropped mask must not trip the "without normalize" warning
        got = convolve(data, kernel, mode="reflect", invalid_mask=np.zeros(data.shape, bool))
    np.testing.assert_allclose(got, convolve(data, kernel, mode="reflect"), rtol=F64_RTOL, atol=F64_ATOL)


def test_invalid_mask_without_normalize_warns():
    data, kernel = make_arrays((8, 9), (3, 3))
    mask = np.zeros(data.shape, bool)
    mask[4, 4] = True
    with pytest.warns(UserWarning, match="invalid_mask"):
        convolve(data, kernel, mode="reflect", invalid_mask=mask)


def test_negative_axes_normalized():
    """``axes=(-1,)`` resolves to the last axis (same result as the positive index)."""
    data, kernel = make_arrays((4, 20), (5,))
    got = convolve(data, kernel, axes=(-1,), mode="reflect")
    exp = convolve(data, kernel, axes=(1,), mode="reflect")
    np.testing.assert_allclose(got, exp, rtol=F64_RTOL, atol=F64_ATOL)


# -- Normalization guard (derivative raises, negative warns) --------------------------------


def test_derivative_kernel_normalize_raises():
    """A kernel summing to ~0 (a derivative) cannot be normalized -- pins the docstring Warning."""
    data = make_arrays((6, 7), (1,))[0]
    with pytest.raises(ValueError, match="sums to ~0"):
        convolve(data, np.array([1.0, -2.0, 1.0]), axes=(1,), normalize=True)


def test_negative_kernel_normalize_warns_but_runs():
    """A negative-weight kernel that sums away from 0 warns, but still produces a finite result."""
    data = make_arrays((6, 7), (1,))[0]
    kernel = np.array([-1.0, 3.0, -1.0])  # sum 1, has negative weights
    with pytest.warns(UserWarning, match="negative kernel"):
        result = convolve(data, kernel, axes=(1,), mode="reflect", normalize=True)
    assert np.isfinite(result).all()


# -- Scalar-kernel fast path (_convolve_with_scalar) ----------------------------------------


def test_scalar_kernel_scales():
    data = make_arrays((5, 6), (1,))[0]
    np.testing.assert_allclose(convolve(data, np.array(3.0)), data * 3.0, rtol=F64_RTOL, atol=F64_ATOL)


def test_scalar_kernel_normalize_is_identity():
    data = make_arrays((5, 6), (1,))[0]
    np.testing.assert_allclose(convolve(data, np.array(5.0), normalize=True), data, rtol=F64_RTOL, atol=F64_ATOL)


def test_scalar_kernel_mask_biased_is_zero_and_warns():
    data = make_arrays((5, 6), (1,))[0]
    mask = np.zeros(data.shape, bool)
    mask[1, 1] = True
    with pytest.warns(UserWarning, match="invalid_mask"):
        biased = convolve(data, np.array(3.0), invalid_mask=mask)
    assert biased[1, 1] == 0.0
    assert np.isclose(biased[0, 0], data[0, 0] * 3.0)


def test_scalar_kernel_mask_normalized_is_nan():
    data = make_arrays((5, 6), (1,))[0]
    mask = np.zeros(data.shape, bool)
    mask[1, 1] = True
    result = convolve(data, np.array(3.0), normalize=True, invalid_mask=mask)
    assert np.isnan(result[1, 1])
    assert np.isclose(result[0, 0], data[0, 0])


@pytest.mark.parametrize("normalize", [False, True])
def test_convolve_with_scalar_allocates_when_output_none(normalize):
    """Direct unit test of the allocating branch (``output=None``), unreachable through ``convolve``."""
    data = np.arange(6.0).reshape(2, 3)
    mask = np.zeros(data.shape, bool)
    mask[0, 1] = True
    dtype = np.dtype(np.float64)
    out = _convolve_with_scalar(data, 2.0, mask, dtype, normalize=normalize)
    assert out.dtype == dtype
    assert out is not data  # a fresh array was allocated
    assert np.isnan(out[0, 1]) if normalize else out[0, 1] == 0.0
    assert out[1, 1] == (data[1, 1] if normalize else data[1, 1] * 2.0)


# -- Normalization numerics, no mask (edgeless-specific) ------------------------------------


@pytest.mark.parametrize("mode", ALL_MODES)
def test_normalize_no_mask_divides_by_kernel_sum(mode):
    """In a non-'ignore' mode the whole kernel always sees valid data, so normalize divides by sum(k)."""
    data, _ = make_arrays((9, 10), (1,))
    kernel = np.random.default_rng(1).random((3, 4))  # non-negative, sum != 0
    got = convolve(data, kernel, mode=mode, normalize=True)
    exp = ndi.convolve(data, kernel, mode=mode, cval=0.0, axes=(0, 1)) / kernel.sum()
    np.testing.assert_allclose(got, exp, rtol=F64_RTOL, atol=F64_ATOL)


def test_normalize_constant_cval_adds_valid_outside():
    """``mode='constant'`` with ``cval!=0`` and ``normalize``: the outside is valid data equal to cval."""
    data, _ = make_arrays((8, 9), (1,))
    kernel = np.random.default_rng(2).random((3, 4))
    cval = 1.7
    got = convolve(data, kernel, mode="constant", cval=cval, normalize=True)
    exp = ndi.convolve(data, kernel, mode="constant", cval=cval, axes=(0, 1)) / kernel.sum()
    np.testing.assert_allclose(got, exp, rtol=F64_RTOL, atol=F64_ATOL)


# -- invalid_mask numerics (edgeless-specific) ----------------------------------------------


def _masked_reference(data, kernel, mask, *, mode, cval, weights_cval):
    """Manual masked normalized convolution: conv(data*valid) / conv(valid), via ndimage."""
    valid = (~mask).astype(float)
    numerator = ndi.convolve(data * valid, kernel, mode=mode, cval=cval, axes=(0, 1))
    weights = ndi.convolve(valid, kernel, mode=mode, cval=weights_cval, axes=(0, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = numerator / weights
    expected[weights <= 1000 * np.finfo(np.float64).eps * kernel.sum()] = np.nan
    return expected


def test_mask_normalize_ignore_matches_manual():
    """mode='ignore': the outside is invalid (validity 0), numerator and weights are zero-padded."""
    data, _ = make_arrays((10, 11), (1,))
    kernel = np.random.default_rng(3).random((3, 4))
    mask = np.zeros(data.shape, bool)
    mask[3, 3] = True
    mask[5:7, 2:4] = True
    got = convolve(data, kernel, mode="ignore", normalize=True, invalid_mask=mask)
    exp = _masked_reference(data, kernel, mask, mode="constant", cval=0.0, weights_cval=0.0)
    np.testing.assert_allclose(got, exp, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_normalize_constant_counts_outside_as_valid():
    """mode='constant': the outside is valid (cval in the numerator, weight 1 in the denominator)."""
    data, _ = make_arrays((10, 11), (1,))
    kernel = np.random.default_rng(4).random((3, 4))
    mask = np.zeros(data.shape, bool)
    mask[3, 3] = True
    mask[5:7, 2:4] = True
    cval = 0.7
    got = convolve(data, kernel, mode="constant", cval=cval, normalize=True, invalid_mask=mask)
    exp = _masked_reference(data, kernel, mask, mode="constant", cval=cval, weights_cval=1.0)
    np.testing.assert_allclose(got, exp, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_fills_nan_holes():
    rng = np.random.default_rng(5)
    data = 1.0 + rng.random((20, 20))
    data[8:12, 8:12] = np.nan
    result = convolve(data, np.ones((5, 5)), mode="ignore", normalize=True, invalid_mask=np.isnan(data))
    assert np.isfinite(result).all()  # holes filled from valid neighbours


def test_fully_surrounded_hole_is_nan():
    """An output whose entire kernel neighbourhood is masked has no valid sample -> NaN."""
    data = make_arrays((7, 7), (1,))[0]
    mask = np.zeros(data.shape, bool)
    mask[2:5, 2:5] = True  # the 3x3 neighbourhood of (3, 3) is fully masked
    result = convolve(data, np.ones((3, 3)), mode="ignore", normalize=True, invalid_mask=mask)
    assert np.isnan(result[3, 3])
    assert np.isfinite(result[0, 0])  # a corner still sees valid samples


# -- weight_rtol NaN threshold --------------------------------------------------------------


def test_weight_rtol_forces_nan():
    """A large ``weight_rtol`` marks every output as 'no valid sample' (NaN); the default keeps them."""
    rng = np.random.default_rng(6)
    data = 1.0 + rng.random((10, 10))
    blur = np.ones((3, 3)) / 9.0
    default = convolve(data, blur, mode="ignore", normalize=True)
    huge = convolve(data, blur, mode="ignore", normalize=True, weight_rtol=1e9)
    assert np.isfinite(default).any()
    assert np.isnan(huge).all()


# -- Geometry helpers (FFT sizing) ----------------------------------------------------------


@pytest.mark.parametrize(("m", "reach"), [(5, (2, 2)), (4, (1, 2)), (3, (1, 1)), (1, (0, 0))])
def test_kernel_reach(m, reach):
    assert _kernel_reach(m) == reach


def test_padded_shape_wrap_is_n():
    assert _padded_shape((10,), (3,), "wrap", (0,)) == (10,)


def test_padded_shape_reflect_holds_both_extensions():
    # reflect writes both extensions separately: L >= n + m - 1.
    assert _padded_shape((10,), (5,), "reflect", (0,)) == (sfft.next_fast_len(10 + 5 - 1, real=True),)


def test_padded_shape_ignore_shares_zero_tail():
    # ignore/constant: zeros before and after may share the tail, so L >= max(n+before, n+after, m).
    before, after = _kernel_reach(5)
    expected = sfft.next_fast_len(max(10 + before, 10 + after, 5), real=True)
    assert _padded_shape((10,), (5,), "ignore", (0,)) == (expected,)
    assert _padded_shape((10,), (5,), "constant", (0,)) == (expected,)


def test_spectrum_shape_halves_last_axis():
    assert _spectrum_shape((8, 10)) == (8, 10 // 2 + 1)


# -- Extension helpers (boundary tables) ----------------------------------------------------


def test_source_indices_nearest_clamps():
    got = _source_indices(np.array([-2, -1, 0, 4, 5, 6]), 5, "nearest")
    assert got.tolist() == [0, 0, 0, 4, 4, 4]


def test_source_indices_reflect():
    # d c b a | a b c d | d c b a : index -1 reads 0, -2 reads 1, n reads n-1, n+1 reads n-2.
    got = _source_indices(np.array([-1, -2, 4, 5]), 4, "reflect")
    assert got.tolist() == [0, 1, 3, 2]


def test_source_indices_mirror():
    # d c b | a b c d | c b a : index -1 reads 1, -2 reads 2, n reads n-2, n+1 reads n-3.
    got = _source_indices(np.array([-1, -2, 4, 5]), 4, "mirror")
    assert got.tolist() == [1, 2, 2, 1]


def test_source_indices_mirror_length_one_axis():
    """A length-1 axis has nothing to mirror: every out-of-range read maps to index 0 (line 29)."""
    got = _source_indices(np.array([-1, 1, 2]), 1, "mirror")
    assert got.tolist() == [0, 0, 0]


def test_source_indices_unsupported_mode_raises():
    with pytest.raises(ValueError, match="constant"):
        _source_indices(np.array([0]), 3, "constant")


def test_slice_pair_broadcast_run():
    # step 0: a single source broadcast over the destination run.
    dst, src = _slice_pair(np.array([5]), np.array([2]), 0)
    assert (dst, src) == (slice(5, 6), slice(2, 3))


def test_slice_pair_forward_run():
    # step +1: a forward (increasing) source run.
    dst, src = _slice_pair(np.array([5, 6, 7]), np.array([2, 3, 4]), 1)
    assert (dst, src) == (slice(5, 8), slice(2, 5))


def test_slice_pair_reversed_run_to_zero():
    # step -1 reaching source 0: the reversed slice must stop at None, not -1.
    dst, src = _slice_pair(np.array([8, 9]), np.array([1, 0]), -1)
    assert (dst, src) == (slice(8, 10), slice(1, None, -1))


@pytest.mark.parametrize("mode", ["reflect", "mirror", "nearest"])
def test_length_one_convolved_axis_matches_scipy(mode):
    """A length-1 convolved axis exercises the ``n==1`` extension path end to end."""
    data, kernel = make_arrays((1, 9), (3, 3))
    got = convolve(data, kernel, axes=(0, 1), mode=mode)
    exp = ndi.convolve(data, kernel, mode=mode, axes=(0, 1))
    np.testing.assert_allclose(got, exp, rtol=F64_RTOL, atol=F64_ATOL)


# -- Overlap / chunking helpers -------------------------------------------------------------


def _brute_overlap(conv_shape, kernel, origins):
    """Reference overlap: for each output, the sum of kernel weights landing inside the array."""
    out = np.zeros(conv_shape)
    for idx in np.ndindex(*conv_shape):
        total = 0.0
        for jdx in np.ndindex(*kernel.shape):
            read = tuple(i + m // 2 + o - j for i, j, m, o in zip(idx, jdx, kernel.shape, origins, strict=True))
            if all(0 <= r < n for r, n in zip(read, conv_shape, strict=True)):
                total += kernel[jdx]
        out[idx] = total
    return out


@pytest.mark.parametrize("origins", [(0,), (1,), (-2,)])
def test_overlap_sum_matches_brute_force_1d(origins):
    kernel = np.arange(1.0, 6.0)  # length 5
    np.testing.assert_allclose(_overlap_sum((10,), kernel, origins), _brute_overlap((10,), kernel, origins))


@pytest.mark.parametrize("origins", [(0, 0), (1, -1)])
def test_overlap_sum_matches_brute_force_2d(origins):
    kernel = np.random.default_rng(7).random((3, 4))
    np.testing.assert_allclose(_overlap_sum((6, 7), kernel, origins), _brute_overlap((6, 7), kernel, origins))


def test_iter_blocks_tile_the_batch_axes_exactly_once():
    batch_shape = (2, 3, 4)
    split_axis, chunk_length = 1, 2
    marker = np.zeros(batch_shape, int)
    for index, count in _iter_blocks(batch_shape, split_axis, chunk_length):
        block = marker[index]
        assert block.shape[0] == count  # count is the length along the split axis
        marker[index] += 1
    assert (marker == 1).all()  # every batch slice is covered exactly once
