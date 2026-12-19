"""Tests for ``edgeless.gaussian.gaussian_filter`` and ``convolve``'s ``output`` argument.

A non-``'ignore'`` mode with no mask is a plain convolution, so it must match
``scipy.ndimage.gaussian_filter`` (same 1-D kernels, same boundary modes) across orders, modes,
axes, per-axis parameters and dtypes. The default ``mode='ignore'`` (order 0) path is pinned
against the manual ndimage zero-pad normalization (``conv(data) / conv(ones)``), which it equals by
construction with no invalid samples. The per-axis ``mode``/``normalize`` resolution (``mode=None``,
the mask-forces-normalize rule) and the ``output`` destination argument (including in-place
aliasing) are covered here too.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.ndimage as ndi

from edgeless import convolve, gaussian_filter
from edgeless.separable import _gaussian_kernel1d

# Same tolerances as test_match_ndi: ~1e-14 (float64) and ~1e-6 (float32) observed.
F64_RTOL, F64_ATOL = 1e-6, 1e-9
F32_RTOL, F32_ATOL = 1e-3, 1e-4

ALL_MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]


def _scipy_axes(axes, ndim):
    """Edgeless filters every axis when ``axes is None``; scipy needs them spelled out."""
    return tuple(range(ndim)) if axes is None else axes


def assert_matches_ndimage(
    data, sigma, *, order=0, mode="reflect", axes=None, truncate=4.0, rtol=F64_RTOL, atol=F64_ATOL
):
    """A non-'ignore' mode with no mask is a plain convolution, so it equals ``ndi.gaussian_filter``."""
    result = gaussian_filter(data, sigma, order=order, mode=mode, axes=axes, truncate=truncate)
    expected = ndi.gaussian_filter(
        data, sigma=sigma, order=order, mode=mode, axes=_scipy_axes(axes, data.ndim), truncate=truncate
    )
    np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
    return result


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_matches_ndimage_modes_and_orders(mode, order):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((30, 31))
    assert_matches_ndimage(data, 2.3, order=order, mode=mode)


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
    assert_matches_ndimage(data, 1.7, mode="reflect", axes=axes)


def test_per_axis_sigma_order_mode():
    rng = np.random.default_rng(2)
    data = rng.standard_normal((16, 17, 18))
    # scipy takes per-axis sigma/order/mode the same way (a sequence matching the axes).
    result = gaussian_filter(data, sigma=(1.0, 2.0, 3.0), order=(0, 1, 0), mode=["reflect", "nearest", "mirror"])
    expected = ndi.gaussian_filter(
        data, sigma=[1.0, 2.0, 3.0], order=[0, 1, 0], mode=["reflect", "nearest", "mirror"], axes=(0, 1, 2)
    )
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_per_axis_matches_axes_subset():
    rng = np.random.default_rng(3)
    data = rng.standard_normal((6, 20, 21))
    result = gaussian_filter(data, sigma=(2.0, 3.0), mode="reflect", axes=(1, 2))
    expected = ndi.gaussian_filter(data, sigma=[2.0, 3.0], mode="reflect", axes=(1, 2))
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_per_axis_truncate_uniform_matches_scalar_and_ndimage():
    """A uniform per-axis ``truncate`` equals the scalar form and matches ndimage's scalar ``truncate``."""
    rng = np.random.default_rng(16)
    data = rng.standard_normal((20, 21))
    seq = gaussian_filter(data, 2.0, mode="reflect", truncate=(3.0, 3.0))
    scalar = gaussian_filter(data, 2.0, mode="reflect", truncate=3.0)
    np.testing.assert_allclose(seq, scalar, rtol=F64_RTOL, atol=F64_ATOL)
    expected = ndi.gaussian_filter(data, 2.0, mode="reflect", truncate=3.0, axes=(0, 1))
    np.testing.assert_allclose(seq, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_per_axis_truncate_distinct_matches_ndimage_1d():
    """Distinct per-axis ``truncate`` equals ndimage's 1-D filter applied axis by axis.

    scipy's ``gaussian_filter`` has only a scalar ``truncate`` (hence the distinct kernel sizes give
    full control over each axis), so the reference is built from ``gaussian_filter1d`` per axis.
    """
    rng = np.random.default_rng(17)
    data = rng.standard_normal((30, 31))
    result = gaussian_filter(data, 3.0, mode="reflect", truncate=(2.0, 4.0))
    expected = ndi.gaussian_filter1d(data, 3.0, axis=0, mode="reflect", truncate=2.0)
    expected = ndi.gaussian_filter1d(expected, 3.0, axis=1, mode="reflect", truncate=4.0)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_truncate_sequence_length_mismatch_raises():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="truncate"):
        gaussian_filter(data, 2.0, truncate=(1.0, 2.0), axes=(0, 1, 2))


def test_float32_dtype_preserved():
    rng = np.random.default_rng(4)
    data = rng.standard_normal((40, 40)).astype(np.float32)
    result = gaussian_filter(data, 3.0, mode="reflect")
    assert result.dtype == np.float32

    expected = ndi.gaussian_filter(data.astype(np.float64), 3.0, mode="reflect", axes=(0, 1))
    np.testing.assert_allclose(result, expected, rtol=F32_RTOL, atol=F32_ATOL)


def test_integer_input_promoted_to_float():
    """Integer input is promoted to float and equals the float filter.

    edgeless always computes in float, unlike scipy which stores the integer intermediates in the
    integer output dtype (truncating between axes), so the float reference is the right one here.
    """
    rng = np.random.default_rng(5)
    data = rng.integers(-20, 21, size=(20, 21))
    result = gaussian_filter(data, 2.0, mode="reflect")

    assert result.dtype == np.result_type(data.dtype, np.float32)
    expected = ndi.gaussian_filter(data.astype(np.float64), 2.0, mode="reflect", axes=(0, 1))
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


@pytest.mark.parametrize("shape", [(60,), (20, 21), (8, 9, 10)])
def test_ignore_normalize_matches_ndimage_manual(shape):
    """Default mode (order 0 -> 'ignore', normalized), no mask == manual ndimage zero-pad norm."""
    rng = np.random.default_rng(6)
    data = rng.standard_normal(shape)
    sigma = 2.5

    numerator = ndi.gaussian_filter(data, sigma, mode="constant", cval=0.0, axes=tuple(range(data.ndim)))
    weights = ndi.gaussian_filter(np.ones_like(data), sigma, mode="constant", cval=0.0, axes=tuple(range(data.ndim)))
    expected = numerator / weights

    result = gaussian_filter(data, sigma)  # default mode=None -> 'ignore' for order 0, normalized
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_ignore_normalize_reweights_borders():
    """A positive signal stays >= its min: borders are re-weighted, not darkened towards 0."""
    rng = np.random.default_rng(7)
    data = 1.0 + rng.random((48, 48))
    result = gaussian_filter(data, 4.0)  # default mode='ignore', normalize=True
    assert result.min() > 1.0


@pytest.mark.parametrize("order", [1, 2, 3])
def test_derivative_default_mode_is_reflect_unnormalized(order):
    """A derivative axis resolves mode=None to 'reflect' and is never normalized (no raise/warn)."""
    rng = np.random.default_rng(8)
    data = rng.standard_normal((20, 21))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a derivative must not raise or warn anymore
        result = gaussian_filter(data, 2.0, order=order)  # mode=None -> 'reflect' for order >= 1
    expected = ndi.gaussian_filter(data, 2.0, order=order, mode="reflect", axes=(0, 1))
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_mode_none_resolves_per_axis_from_order():
    """mode=None picks 'ignore' for a smoothing axis and 'reflect' for a derivative axis, per axis."""
    rng = np.random.default_rng(15)
    data = rng.standard_normal((24, 25))
    auto = gaussian_filter(data, sigma=(2.0, 3.0), order=(0, 1))  # mode=None
    explicit = gaussian_filter(data, sigma=(2.0, 3.0), order=(0, 1), mode=("ignore", "reflect"))
    np.testing.assert_allclose(auto, explicit, rtol=F64_RTOL, atol=F64_ATOL)


def test_sigma_zero_axis_is_identity():
    rng = np.random.default_rng(9)
    data = rng.standard_normal((20, 21))
    # Only axis 1 is filtered; axis 0 (sigma 0) is skipped.
    result = gaussian_filter(data, sigma=(0.0, 2.0), mode="reflect")
    expected = ndi.gaussian_filter(data, sigma=[0.0, 2.0], mode="reflect", axes=(0, 1))
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_all_zero_sigma_returns_copy():
    rng = np.random.default_rng(10)
    data = rng.standard_normal((20, 21))
    result = gaussian_filter(data, sigma=0.0)
    np.testing.assert_allclose(result, data)
    assert result.dtype == np.float64


def test_output_argument_is_written_and_returned():
    rng = np.random.default_rng(11)
    data = rng.standard_normal((20, 21))
    out = np.empty(data.shape, np.float64)
    result = gaussian_filter(data, 2.0, mode="reflect", output=out)
    assert result is out
    np.testing.assert_allclose(out, gaussian_filter(data, 2.0, mode="reflect"))


def test_output_bad_shape_or_dtype_raises():
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="shape"):
        gaussian_filter(data, 2.0, output=np.empty((20, 20)))
    with pytest.raises(ValueError, match="dtype"):
        gaussian_filter(data, 2.0, output=np.empty((20, 21), np.float32))


@pytest.mark.parametrize("axis", [5, -4])
def test_axes_out_of_range_raises(axis):
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="out of bounds"):
        gaussian_filter(data, 2.0, axes=(axis,))


def test_axes_must_be_unique():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="unique"):
        gaussian_filter(data, 2.0, axes=(0, 0))


def test_sequence_length_mismatch_raises():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="sigma"):
        gaussian_filter(data, sigma=(1.0, 2.0), axes=(0, 1, 2))


def test_negative_order_raises():
    """A negative derivative order is rejected by the vendored ``_gaussian_kernel1d``."""
    data = np.zeros((20, 21))
    with pytest.raises(ValueError, match="non-negative"):
        gaussian_filter(data, 2.0, order=-1)


# -- invalid_mask: separable numerator/weights, divided once (any axis count, per-axis modes) ---


def _gk(sigma, order=0, truncate=4.0):
    """The same 1-D Gaussian kernel gaussian_filter builds, for the convolve reference."""
    return _gaussian_kernel1d(sigma, order, int(truncate * sigma + 0.5))


def test_mask_multi_axis_matches_exact_nd():
    """A mask over >1 filtered axis stays separable and equals the exact N-D outer-product convolution.

    The separable numerator/weights passes reproduce the single N-D normalized convolution, with no
    fallback and no warning.
    """
    rng = np.random.default_rng(20)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[20, 20] = True
    mask[5:8, 30:33] = True

    kernel = np.outer(_gk(3.0), _gk(2.0))
    expected = convolve(data, kernel, axes=(0, 1), mode="ignore", normalize=True, invalid_mask=mask)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no fallback: the separable masked path must not warn
        result = gaussian_filter(data, (3.0, 2.0), invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


@pytest.mark.parametrize(("mode", "cval"), [("reflect", 0.0), ("constant", 0.7)])
def test_mask_multi_axis_non_ignore_mode_matches_exact_nd(mode, cval):
    """A multi-axis mask in a non-'ignore' uniform mode also equals the exact N-D convolution.

    This pins the per-axis outside-weight handling (the extension for 'reflect', the cval=1 outside
    weight for 'constant') against the single N-D normalized convolution.
    """
    rng = np.random.default_rng(26)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[20, 20] = True
    mask[5:8, 30:33] = True

    kernel = np.outer(_gk(3.0), _gk(2.0))
    expected = convolve(data, kernel, axes=(0, 1), mode=mode, cval=cval, normalize=True, invalid_mask=mask)
    result = gaussian_filter(data, (3.0, 2.0), mode=mode, cval=cval, invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_single_axis_is_exact_and_silent():
    """A single filtered axis handles the mask exactly with one 1-D pass: no fallback, no warning."""
    rng = np.random.default_rng(21)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[:, 30:33] = True

    expected = convolve(data, _gk(2.5), axes=(1,), mode="ignore", normalize=True, invalid_mask=mask)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        result = gaussian_filter(data, 2.5, axes=(1,), invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_forces_normalize_in_non_ignore_mode():
    """A mask turns normalization on even for a non-'ignore' mode, so holes are re-weighted."""
    rng = np.random.default_rng(24)
    data = rng.standard_normal((40, 41))
    mask = np.zeros(data.shape, bool)
    mask[:, 30:33] = True

    # order 0 + mode='reflect' + mask -> normalized (conv(data, k) / conv(valid, k)), not plain.
    expected = convolve(data, _gk(2.5), axes=(1,), mode="reflect", normalize=True, invalid_mask=mask)
    result = gaussian_filter(data, 2.5, axes=(1,), mode="reflect", invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_with_derivative_order_raises():
    """A mask needs normalization, undefined for a derivative kernel, so any non-zero order raises."""
    data = np.zeros((20, 21))
    mask = np.zeros(data.shape, bool)
    mask[5, 5] = True
    # Multi-axis smoothing + derivative mix.
    with pytest.raises(ValueError, match="order 0 on every filtered axis"):
        gaussian_filter(data, (2.0, 2.0), order=(0, 2), mode="constant", invalid_mask=mask)
    # Single filtered axis, derivative: also rejected (would otherwise be an unnormalized mask).
    with pytest.raises(ValueError, match="order 0 on every filtered axis"):
        gaussian_filter(data, 2.0, order=1, axes=(1,), invalid_mask=mask)


def test_mask_skipped_derivative_axis_does_not_raise():
    """A derivative axis with sigma 0 is not filtered, so a mask over the rest is fine."""
    rng = np.random.default_rng(25)
    data = rng.standard_normal((30, 31))
    mask = np.zeros(data.shape, bool)
    mask[:, 15] = True
    # order=(0, 1) but sigma=(2, 0): axis 1 is skipped, only the order-0 axis 0 is filtered.
    expected = convolve(data, _gk(2.0), axes=(0,), mode="ignore", normalize=True, invalid_mask=mask)
    result = gaussian_filter(data, sigma=(2.0, 0.0), order=(0, 1), invalid_mask=mask)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_mask_fills_nan_holes():
    rng = np.random.default_rng(22)
    data = 1.0 + rng.random((40, 40))
    data[18:22, 18:22] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the separable masked path must not warn
        result = gaussian_filter(data, (3.0, 3.0), invalid_mask=np.isnan(data))
    assert np.isfinite(result).all()  # holes filled from valid neighbours


def test_mask_multi_axis_mixed_modes():
    """Per-axis modes are honored with a multi-axis mask (no longer rejected).

    There is no single N-D reference for mixed modes, so this pins the contract against a manual
    separable computation on ``convolve``: the numerator convolves ``data * valid`` axis by axis
    with each axis's mode, the weights convolve ``valid`` with the same mode (outside value 1 for
    'constant', else 0), divided once. It mirrors the implementation but guards the per-axis mode
    and cval mapping against regressions.
    """
    rng = np.random.default_rng(27)
    data = rng.standard_normal((30, 31))
    mask = np.zeros(data.shape, bool)
    mask[10, 10] = True
    mask[20:23, 5:8] = True

    result = gaussian_filter(data, (2.0, 3.0), mode=("reflect", "constant"), cval=0.4, invalid_mask=mask)

    # Manual separable reference: numerator conv(data * valid), weights conv(valid), divided once;
    # axis 0 is 'reflect', axis 1 is 'constant' (outside = cval in the numerator, 1 in the weights).
    numerator = convolve(data * ~mask, _gk(2.0), axes=(0,), mode="reflect")
    numerator = convolve(numerator, _gk(3.0), axes=(1,), mode="constant", cval=0.4)
    weights = convolve((~mask).astype(np.float64), _gk(2.0), axes=(0,), mode="reflect")
    weights = convolve(weights, _gk(3.0), axes=(1,), mode="constant", cval=1.0)
    expected = numerator / weights
    expected[weights <= 1000 * np.finfo(np.float64).eps] = np.nan

    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_all_false_mask_equivalent_to_no_mask():
    rng = np.random.default_rng(23)
    data = rng.standard_normal((30, 31))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an all-False mask is dropped: no fallback, no warning
        result = gaussian_filter(data, (2.0, 3.0), invalid_mask=np.zeros(data.shape, bool))
    np.testing.assert_allclose(result, gaussian_filter(data, (2.0, 3.0)))


# -- per-axis cval ------------------------------------------------------------------------------


def test_per_axis_cval_uniform_matches_scalar_and_ndimage():
    """A uniform per-axis ``cval`` equals the scalar form and matches ndimage's scalar ``cval``."""
    rng = np.random.default_rng(30)
    data = rng.standard_normal((20, 21))
    seq = gaussian_filter(data, 2.0, mode="constant", cval=(0.7, 0.7))
    scalar = gaussian_filter(data, 2.0, mode="constant", cval=0.7)
    np.testing.assert_allclose(seq, scalar, rtol=F64_RTOL, atol=F64_ATOL)
    expected = ndi.gaussian_filter(data, 2.0, mode="constant", cval=0.7, axes=(0, 1))
    np.testing.assert_allclose(seq, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_per_axis_cval_distinct_matches_ndimage_1d():
    """Distinct per-axis ``cval`` equals ndimage's 1-D constant filter applied axis by axis.

    scipy's ``gaussian_filter`` has only a scalar ``cval``, so the reference is built from
    ``gaussian_filter1d`` with each axis's own ``cval`` (an independent, non-edgeless reference).
    """
    rng = np.random.default_rng(31)
    data = rng.standard_normal((30, 31))
    result = gaussian_filter(data, (2.0, 3.0), mode="constant", cval=(0.5, -1.0))
    expected = ndi.gaussian_filter1d(data, 2.0, axis=0, mode="constant", cval=0.5)
    expected = ndi.gaussian_filter1d(expected, 3.0, axis=1, mode="constant", cval=-1.0)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_per_axis_cval_with_mask_uniform_matches_scalar():
    """In the masked path too, a uniform per-axis ``cval`` reduces to the scalar form."""
    rng = np.random.default_rng(32)
    data = rng.standard_normal((30, 31))
    mask = np.zeros(data.shape, bool)
    mask[10, 10] = True
    mask[20:23, 5:8] = True
    seq = gaussian_filter(data, (2.0, 3.0), mode="constant", cval=(0.7, 0.7), invalid_mask=mask)
    scalar = gaussian_filter(data, (2.0, 3.0), mode="constant", cval=0.7, invalid_mask=mask)
    np.testing.assert_allclose(seq, scalar, rtol=F64_RTOL, atol=F64_ATOL, equal_nan=True)


def test_cval_sequence_length_mismatch_raises():
    data = np.zeros((4, 5, 6))
    with pytest.raises(ValueError, match="cval"):
        gaussian_filter(data, 2.0, cval=(0.0, 1.0), axes=(0, 1, 2))


# -- convolve's output argument ----------------------------------------------------------------


def _blur_kernel(sigma=2.0, radius=6):
    g = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return g / g.sum()


def test_convolve_output_matches_allocating():
    rng = np.random.default_rng(12)
    data = rng.standard_normal((30, 31))
    kernel = np.outer(_blur_kernel(), _blur_kernel())

    expected = convolve(data, kernel, mode="reflect")
    out = np.empty(data.shape, np.float64)
    result = convolve(data, kernel, mode="reflect", output=out)
    assert result is out
    np.testing.assert_allclose(out, expected, rtol=F64_RTOL, atol=F64_ATOL)


def test_convolve_inplace_aliasing():
    """`output` may alias `data`: each block is copied into a private buffer before being written."""
    rng = np.random.default_rng(13)
    data = rng.standard_normal((40, 41)).astype(np.float32)
    kernel = np.outer(_blur_kernel(), _blur_kernel())

    expected = convolve(data, kernel, mode="reflect")
    buffer = data.copy()
    convolve(buffer, kernel, mode="reflect", output=buffer)
    np.testing.assert_allclose(buffer, expected, rtol=F32_RTOL, atol=F32_ATOL)


def test_convolve_scalar_kernel_honors_output():
    rng = np.random.default_rng(14)
    data = rng.standard_normal((10, 11))
    out = np.empty(data.shape, np.float64)
    result = convolve(data, np.array(3.0), output=out)
    assert result is out
    np.testing.assert_allclose(out, data * 3.0)


def test_convolve_output_bad_shape_or_dtype_raises():
    data = np.zeros((10, 11))
    kernel = _blur_kernel()
    with pytest.raises(ValueError, match="shape"):
        convolve(data, kernel, axes=(1,), output=np.empty((10, 10)))
    with pytest.raises(ValueError, match="dtype"):
        convolve(data, kernel, axes=(1,), output=np.empty((10, 11), np.float32))
