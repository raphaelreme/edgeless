"""Tests for ``edgeless.separable.separable_convolve``.

A separable filter is one 1-D ``convolve`` per axis, so its ground truth is a single N-D
``convolve`` with the outer-product kernel: both the kernel and every boundary mode are separable,
so applying the 1-D kernels axis by axis equals the N-D convolution. These tests pin that
equivalence for plain and normalized convolutions, the three mask behaviors (biased / normalized /
mixed-raises), per-axis parameters, the ``axes`` default, size-1 kernels and ``output`` handling.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from edgeless import convolve, separable_convolve
from edgeless.separable import _gaussian_kernel1d

F64_RTOL, F64_ATOL = 1e-6, 1e-9
F32_RTOL, F32_ATOL = 1e-3, 1e-4

ALL_MODES = ["ignore", "reflect", "constant", "nearest", "mirror", "wrap"]


def _gk(sigma, order=0, truncate=4.0):
    """A 1-D Gaussian kernel (sums to 1, non-negative) for the normalized references."""
    return _gaussian_kernel1d(sigma, order, int(truncate * sigma + 0.5))


# -- plain convolution == N-D outer-product convolution ----------------------------------------


@pytest.mark.parametrize("mode", ALL_MODES)
def test_matches_outer_product_nd(mode):
    """separable_convolve equals convolve with the outer-product kernel, for every mode.

    Uses ``cval=0`` for ``'constant'``: zero padding is separable for any kernel, whereas a nonzero
    ``cval`` is only separable when each kernel sums to 1 (tested with a Gaussian elsewhere); the
    general nonzero-``cval`` case is pinned against the manual axis-by-axis composition instead.
    """
    rng = np.random.default_rng(0)
    data = rng.standard_normal((30, 31))
    k0, k1 = rng.standard_normal(7), rng.standard_normal(5)

    result = separable_convolve(data, [k0, k1], mode=mode)
    expected = convolve(data, np.outer(k0, k1), axes=(0, 1), mode=mode)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_three_axes_matches_outer_product_nd():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((8, 9, 10))
    kernels = [rng.standard_normal(3), rng.standard_normal(5), rng.standard_normal(4)]

    result = separable_convolve(data, kernels, mode="reflect")
    outer = np.einsum("i,j,k->ijk", *kernels)
    expected = convolve(data, outer, axes=(0, 1, 2), mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_default_axes_are_the_last_n():
    """axes=None filters the last len(kernels) axes (like convolve); earlier axes are batch."""
    rng = np.random.default_rng(2)
    data = rng.standard_normal((4, 20, 21))
    k0, k1 = _gk(2.0), _gk(3.0)

    result = separable_convolve(data, [k0, k1], mode="reflect")  # axes None -> (1, 2)
    expected = separable_convolve(data, [k0, k1], axes=(1, 2), mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)
    nd = convolve(data, np.outer(k0, k1), axes=(1, 2), mode="reflect")
    np.testing.assert_allclose(result, nd, rtol=F64_RTOL, atol=F64_ATOL)


def test_axes_order_respected():
    """Kernel i goes to axes[i]: an unsorted axes maps each kernel to its own axis."""
    rng = np.random.default_rng(3)
    data = rng.standard_normal((20, 21))
    k0, k1 = _gk(2.0), _gk(3.5)

    result = separable_convolve(data, [k0, k1], axes=(1, 0), mode="reflect")
    # k0 -> axis 1, k1 -> axis 0.
    expected = convolve(data, k0, axes=(1,), mode="reflect")
    expected = convolve(expected, k1, axes=(0,), mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_constant_cval_separable_only_for_sum_one_kernels():
    """``mode='constant'`` with ``cval!=0`` is separable iff each kernel sums to 1 (module docstring).

    Sum-1 kernels reproduce the N-D outer-product convolution exactly; arbitrary kernels do not (the
    corner padding differs), though the separable result always equals the axis-by-axis composition.
    """
    rng = np.random.default_rng(40)
    data = rng.standard_normal((20, 21))
    g = _gk(1.5)  # a Gaussian: sums to 1

    sep = separable_convolve(data, [g, g], mode="constant", cval=0.7)
    nd = convolve(data, np.outer(g, g), axes=(0, 1), mode="constant", cval=0.7)
    np.testing.assert_allclose(sep, nd, rtol=F64_RTOL, atol=F64_ATOL)

    k0, k1 = rng.standard_normal(5), rng.standard_normal(7)  # arbitrary, sum != 1
    sep_arb = separable_convolve(data, [k0, k1], mode="constant", cval=0.7)
    nd_arb = convolve(data, np.outer(k0, k1), axes=(0, 1), mode="constant", cval=0.7)
    assert not np.allclose(sep_arb, nd_arb)  # not separable against the single N-D convolution

    manual = convolve(data, k0, axes=(0,), mode="constant", cval=0.7)
    manual = convolve(manual, k1, axes=(1,), mode="constant", cval=0.7)
    np.testing.assert_allclose(sep_arb, manual, rtol=F64_RTOL, atol=F64_ATOL)  # == axis-by-axis


def test_per_axis_origin_matches_axis_by_axis():
    """Per-axis ``origin`` is forwarded to each 1-D convolve."""
    rng = np.random.default_rng(41)
    data = rng.standard_normal((30, 31))
    k0, k1 = rng.standard_normal(4), rng.standard_normal(5)

    result = separable_convolve(data, [k0, k1], mode="reflect", origin=(1, -2))
    expected = convolve(data, k0, axes=(0,), mode="reflect", origin=1)
    expected = convolve(expected, k1, axes=(1,), mode="reflect", origin=-2)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_per_axis_mode_and_cval():
    rng = np.random.default_rng(4)
    data = rng.standard_normal((30, 31))
    k0, k1 = rng.standard_normal(5), rng.standard_normal(7)

    result = separable_convolve(data, [k0, k1], mode=("reflect", "constant"), cval=(0.0, 0.4))
    expected = convolve(data, k0, axes=(0,), mode="reflect")
    expected = convolve(expected, k1, axes=(1,), mode="constant", cval=0.4)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


# -- normalized convolution (no mask) ----------------------------------------------------------


@pytest.mark.parametrize("mode", ["ignore", "reflect", "constant"])
def test_normalize_all_true_matches_nd(mode):
    """normalize=True on every axis == N-D normalized convolution with the outer-product kernel."""
    rng = np.random.default_rng(5)
    data = 1.0 + rng.random((40, 41))
    k0, k1 = _gk(3.0), _gk(2.0)

    result = separable_convolve(data, [k0, k1], mode=mode, normalize=True)
    expected = convolve(data, np.outer(k0, k1), axes=(0, 1), mode=mode, normalize=True)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_per_axis_normalize_without_mask():
    """Per-axis normalize is allowed without a mask (axis 0 re-weighted, axis 1 plain)."""
    rng = np.random.default_rng(6)
    data = 1.0 + rng.random((30, 31))
    k0, k1 = _gk(3.0), _gk(2.0)

    result = separable_convolve(data, [k0, k1], mode=("ignore", "reflect"), normalize=(True, False))
    expected = convolve(data, k0, axes=(0,), mode="ignore", normalize=True)
    expected = convolve(expected, k1, axes=(1,), mode="reflect", normalize=False)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


# -- invalid_mask: biased (default), normalized (all True), mixed (raises) ----------------------


@pytest.mark.parametrize(("mode", "cval"), [("ignore", 0.0), ("constant", 0.7), ("reflect", 0.0)])
def test_mask_normalize_true_matches_nd(mode, cval):
    """Mask + normalize=True everywhere == N-D normalized masked convolution (exact, no fallback)."""
    rng = np.random.default_rng(7)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[20, 20] = True
    mask[5:8, 30:33] = True
    k0, k1 = _gk(3.0), _gk(2.0)

    result = separable_convolve(data, [k0, k1], mode=mode, cval=cval, normalize=True, invalid_mask=mask)
    expected = convolve(data, np.outer(k0, k1), axes=(0, 1), mode=mode, cval=cval, normalize=True, invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_normalize_false_is_biased_like_convolve():
    """Mask + normalize=False (default) == convolve's biased masked result, and warns like it."""
    rng = np.random.default_rng(8)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[:, 30:33] = True
    k0, k1 = _gk(3.0), _gk(2.0)

    with pytest.warns(UserWarning, match="invalid_mask"):
        result = separable_convolve(data, [k0, k1], mode="reflect", invalid_mask=mask)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = convolve(data, np.outer(k0, k1), axes=(0, 1), mode="reflect", invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_mask_mixed_normalize_raises():
    data = np.zeros((20, 21))
    mask = np.zeros(data.shape, bool)
    mask[5, 5] = True
    with pytest.raises(ValueError, match="all True or"):
        separable_convolve(data, [_gk(2.0), _gk(3.0)], normalize=(True, False), invalid_mask=mask)


def test_mask_fills_holes_when_normalized():
    rng = np.random.default_rng(9)
    data = 1.0 + rng.random((40, 40))
    data[18:22, 18:22] = np.nan
    result = separable_convolve(data, [_gk(3.0), _gk(3.0)], normalize=True, invalid_mask=np.isnan(data))
    assert np.isfinite(result).all()  # holes filled from valid neighbours


# -- size-1 kernels, empty kernels, output -----------------------------------------------------


def test_size1_kernel_scales_like_convolve():
    """A size-1 kernel [c] scales by c (convolve's scalar fast path)."""
    rng = np.random.default_rng(10)
    data = rng.standard_normal((20, 21))
    k1 = _gk(2.0)

    result = separable_convolve(data, [np.array([3.0]), k1], axes=(0, 1), mode="reflect")
    expected = convolve(data * 3.0, k1, axes=(1,), mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_size1_kernel_is_identity_when_normalized():
    rng = np.random.default_rng(11)
    data = rng.standard_normal((20, 21))
    result = separable_convolve(data, [np.array([5.0])], axes=(1,), normalize=True)
    np.testing.assert_allclose(result, data, rtol=F64_RTOL, atol=F64_ATOL)


def test_empty_kernels_returns_copy():
    rng = np.random.default_rng(12)
    data = rng.standard_normal((20, 21))
    result = separable_convolve(data, [])
    np.testing.assert_allclose(result, data)
    assert result.dtype == np.float64


def test_empty_kernels_with_mask_follows_normalize():
    """An identity filter with a mask matches convolve's scalar path: NaN if normalized, else 0."""
    rng = np.random.default_rng(13)
    data = rng.standard_normal((20, 21))
    mask = np.zeros(data.shape, bool)
    mask[5, 5] = True

    biased = separable_convolve(data, [], invalid_mask=mask)  # normalize=False: hole biased to 0
    assert biased[5, 5] == 0.0
    assert biased[0, 0] == data[0, 0]

    normalized = separable_convolve(data, [], normalize=True, invalid_mask=mask)  # hole unknown -> NaN
    assert np.isnan(normalized[5, 5])
    assert normalized[0, 0] == data[0, 0]


def test_output_argument_inplace_aliasing():
    rng = np.random.default_rng(14)
    data = rng.standard_normal((40, 41)).astype(np.float32)
    k0, k1 = _gk(2.0), _gk(3.0)

    expected = separable_convolve(data, [k0, k1], mode="reflect")
    buffer = data.copy()
    result = separable_convolve(buffer, [k0, k1], mode="reflect", output=buffer)
    assert result is buffer
    np.testing.assert_allclose(buffer, expected, rtol=F32_RTOL, atol=F32_ATOL)


# -- validation errors -------------------------------------------------------------------------


def test_axes_length_mismatch_raises():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="length"):
        separable_convolve(data, [_gk(2.0), _gk(2.0)], axes=(0,))


def test_non_1d_kernel_raises():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="1-D"):
        separable_convolve(data, [np.ones((3, 3))], axes=(1,))


def test_too_many_kernels_raises():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="dimension"):
        separable_convolve(data, [_gk(2.0), _gk(2.0), _gk(2.0)])


@pytest.mark.parametrize("axis", [5, -4])
def test_axis_out_of_range_raises(axis):
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="out of bounds"):
        separable_convolve(data, [_gk(2.0)], axes=(axis,))


def test_axes_not_unique_raises():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="unique"):
        separable_convolve(data, [_gk(2.0), _gk(2.0)], axes=(0, 0))


def test_mode_sequence_length_mismatch_raises():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="mode"):
        separable_convolve(data, [_gk(2.0), _gk(2.0)], mode=("reflect",))
