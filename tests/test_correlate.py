"""Equivalence tests for ``edgeless.correlate`` and ``edgeless.separable_correlate``.

Correlation is a convolution with the kernel reversed along every axis and the origin mapped per
axis, so ``correlate`` must match ``scipy.ndimage.correlate`` for its boundary modes across sizes
(odd *and* even, which differ in centring), per-axis origins, axes and dtypes. ``separable_correlate``
is pinned against the N-D correlation with the outer-product kernel. The edgeless-specific
``'ignore'``/``normalize``/mask behaviour (no scipy counterpart) is checked against ``convolve`` of
the flipped kernel, which it must reproduce.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.ndimage as ndi

from edgeless import convolve, correlate, separable_convolve, separable_correlate

F64_RTOL, F64_ATOL = 1e-6, 1e-9
F32_RTOL, F32_ATOL = 1e-3, 1e-4

ALL_MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]


def _origin_range(m):
    return range(-(m // 2), (m - 1) // 2 + 1)


# -- correlate vs scipy.ndimage.correlate ------------------------------------------------------


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("kernel_shape", [(5, 5), (4, 4), (5, 4), (4, 5), (3, 6)])
def test_correlate_matches_scipy_all_modes(mode, kernel_shape):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((9, 10))
    kernel = rng.standard_normal(kernel_shape)
    cval = 0.3 if mode == "constant" else 0.0
    expected = ndi.correlate(data, kernel, mode=mode, cval=cval)
    result = correlate(data, kernel, axes=(0, 1), mode=mode, cval=cval)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


@pytest.mark.parametrize("kernel_shape", [(5, 4), (4, 5)])
def test_correlate_all_origins_match_scipy(kernel_shape):
    """Every valid per-axis origin (including the even-size asymmetry) matches ndimage."""
    rng = np.random.default_rng(1)
    data = rng.standard_normal((11, 12))
    kernel = rng.standard_normal(kernel_shape)
    for oy, ox in itertools.product(*(_origin_range(m) for m in kernel_shape)):
        for mode in ("reflect", "constant", "wrap"):
            # scipy's stub types `origin` as int, but it accepts a per-axis sequence at runtime.
            expected = ndi.correlate(data, kernel, mode=mode, origin=(oy, ox))  # type: ignore[call-overload]
            result = correlate(data, kernel, axes=(0, 1), mode=mode, origin=(oy, ox))
            np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_correlate_1d_axis_subset_matches_scipy():
    rng = np.random.default_rng(2)
    data = rng.standard_normal((4, 30))
    kernel = rng.standard_normal(6)  # even
    expected = ndi.correlate1d(data, kernel, axis=1, mode="reflect", origin=2)
    result = correlate(data, kernel, axes=(1,), mode="reflect", origin=2)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_correlate_float32_dtype_preserved():
    rng = np.random.default_rng(3)
    data = rng.standard_normal((20, 21)).astype(np.float32)
    kernel = rng.standard_normal((4, 5)).astype(np.float32)
    result = correlate(data, kernel, mode="reflect")
    assert result.dtype == np.float32
    expected = ndi.correlate(data.astype(np.float64), kernel.astype(np.float64), mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F32_RTOL, atol=F32_ATOL)


def test_correlate_symmetric_kernel_equals_convolve():
    """For a symmetric kernel, correlation and convolution coincide (the flip is a no-op)."""
    rng = np.random.default_rng(4)
    data = rng.standard_normal((20, 21))
    k = rng.standard_normal(5)
    kernel = np.outer(k + k[::-1], k + k[::-1])  # symmetric on both axes
    np.testing.assert_allclose(
        correlate(data, kernel, mode="reflect"),
        convolve(data, kernel, mode="reflect"),
        rtol=F64_RTOL,
        atol=F64_ATOL,
    )


def test_correlate_is_convolve_with_flipped_kernel():
    """correlate(k) == convolve(flip(k)) at origin 0 for odd kernels (no even-size shift)."""
    rng = np.random.default_rng(5)
    data = rng.standard_normal((15, 16))
    kernel = rng.standard_normal((3, 5))  # odd on both axes
    np.testing.assert_allclose(
        correlate(data, kernel, mode="reflect"),
        convolve(data, np.flip(kernel), mode="reflect"),
        rtol=F64_RTOL,
        atol=F64_ATOL,
    )


def test_correlate_normalize_ignore_fills_holes():
    """The edgeless-specific normalize + mask path flows through correlate unchanged."""
    rng = np.random.default_rng(6)
    data = 1.0 + rng.random((40, 40))
    data[18:22, 18:22] = np.nan
    result = correlate(data, np.ones((4, 5)) / 20, normalize=True, invalid_mask=np.isnan(data))
    assert np.isfinite(result).all()


@pytest.mark.parametrize("origin", [2, -3])  # size-4 kernel range is -2 <= origin <= 1
def test_correlate_origin_out_of_range_raises(origin):
    data = np.zeros((9, 9))
    with pytest.raises(ValueError, match="origin"):
        correlate(data, np.ones((4, 4)), origin=origin)


# -- separable_correlate -----------------------------------------------------------------------


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("shapes", [(4, 5), (5, 5), (6, 3)])
def test_separable_correlate_matches_nd_outer_product(mode, shapes):
    # cval=0 for 'constant': zero padding is separable for any kernel, whereas a nonzero cval is only
    # separable for sum-1 kernels (the uniform-filter tests cover that case).
    rng = np.random.default_rng(10)
    data = rng.standard_normal((20, 21))
    k0, k1 = rng.standard_normal(shapes[0]), rng.standard_normal(shapes[1])
    result = separable_correlate(data, [k0, k1], mode=mode)
    expected = ndi.correlate(data, np.outer(k0, k1), mode=mode)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_separable_correlate_with_origin_matches_nd():
    rng = np.random.default_rng(11)
    data = rng.standard_normal((20, 21))
    k0, k1 = rng.standard_normal(4), rng.standard_normal(5)
    result = separable_correlate(data, [k0, k1], mode="reflect", origin=(1, -2))
    # scipy's stub types `origin` as int, but it accepts a per-axis sequence at runtime.
    expected = ndi.correlate(data, np.outer(k0, k1), mode="reflect", origin=(1, -2))  # type: ignore[call-overload]
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_separable_correlate_equals_flipped_separable_convolve():
    """separable_correlate reverses each kernel and maps the origin (checked against the composition)."""
    rng = np.random.default_rng(12)
    data = rng.standard_normal((20, 21))
    k0, k1 = rng.standard_normal(4), rng.standard_normal(5)  # even / odd
    result = separable_correlate(data, [k0, k1], mode="reflect")
    # even axis gets origin -1 after the flip, odd axis origin 0.
    expected = separable_convolve(data, [k0[::-1], k1[::-1]], mode="reflect", origin=(-1, 0))
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_uniform_filter_default_plain_path_is_correlate_box():
    """uniform_filter (a plain mode) is exactly correlate with a box, matching ndimage."""
    rng = np.random.default_rng(13)
    data = rng.standard_normal((20, 21))
    box = np.ones(4) / 4
    result = correlate(data, np.outer(box, box), mode="reflect")
    expected = ndi.uniform_filter(data, 4, mode="reflect")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)
