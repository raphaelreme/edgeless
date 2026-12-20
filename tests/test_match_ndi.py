"""Equivalence tests: ``edgeless.convolve`` vs ``scipy.ndimage.convolve``.

These cover the plain convolution path (``normalize=False``), which must match
``scipy.ndimage.convolve`` to floating-point error for the same arguments, across every
boundary mode and for data up to 5-D with kernels up to 3-D. The ``mode="ignore"``
normalization is also pinned here, against a manual ndimage zero-pad normalization
(``conv(data) / conv(ones)``) which it equals by construction. The general normalization
numerics with other modes and the invalid-mask behaviour are edgeless-specific (no scipy
counterpart) and are not tested here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.ndimage as ndi

from edgeless.convolve import convolve

# scipy maps both 'wrap' and 'grid-wrap' to the pure periodic extension in recent versions,
# and 'grid-mirror'/'grid-constant' to 'reflect'/'constant'; edgeless aliases them the same way.
ALL_MODES = ["reflect", "constant", "nearest", "mirror", "wrap", "grid-constant", "grid-mirror", "grid-wrap"]

# Observed errors are ~1e-14 (float64) and ~1e-6 (float32) for O(1..10) values, so these
# tolerances never flake yet still catch the O(1)+ discrepancies a real bug produces.
F64_RTOL, F64_ATOL = 1e-6, 1e-9
F32_RTOL, F32_ATOL = 1e-3, 1e-4


def make_arrays(data_shape, kernel_shape, *, seed=0, dtype=np.float64):
    """Reproducible random data and kernel of the requested shapes and dtype."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal(data_shape).astype(dtype)
    kernel = rng.standard_normal(kernel_shape).astype(dtype)
    return data, kernel


def assert_matches_scipy(
    data, kernel, *, mode="constant", cval=0.0, axes=None, origin=0, rtol=F64_RTOL, atol=F64_ATOL, **kwargs
):
    """Assert ``edgeless.convolve`` matches ``scipy.ndimage.convolve`` for the same arguments.

    ``axes`` defaults to edgeless's default (the last ``kernel.ndim`` axes); scipy has no such
    default (it filters over every axis), so the same explicit ``axes`` is passed to both.
    """
    if axes is None:
        axes = tuple(range(data.ndim - kernel.ndim, data.ndim))

    expected = ndi.convolve(data, kernel, mode=mode, cval=cval, axes=axes, origin=origin)
    result = convolve(data, kernel, axes=axes, mode=mode, cval=cval, origin=origin, **kwargs)

    np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
    return result


@pytest.mark.parametrize("mode", ALL_MODES)
def test_matches_scipy_all_modes(mode):
    # A reach>=2 kernel (3, 4, 5) keeps every boundary mode genuinely distinct
    # (reflect/nearest/mirror coincide only for reach-1 kernels).
    data, kernel = make_arrays((7, 8, 9), (3, 4, 5))
    assert_matches_scipy(data, kernel, mode=mode)


@pytest.mark.parametrize(
    ("data_shape", "kernel_shape", "axes"),
    [
        ((40,), (7,), None),  # 1D / 1D
        ((9, 8), (3, 4), None),  # 2D / 2D
        ((6, 7, 8), (3, 3, 3), None),  # 3D / 3D
        ((4, 5, 6), (5,), (2,)),  # 3D / 1D
        ((3, 8, 9), (4, 4), (1, 2)),  # 3D / 2D
        ((3, 4, 8, 9), (4, 4), (2, 3)),  # 4D / 2D
        ((3, 4, 5, 6, 7), (3, 3, 3), None),  # 5D / 3D, default last-3 axes
        ((3, 4, 5, 6, 7), (3, 3, 3), (0, 2, 4)),  # 5D / 3D, sorted non-contiguous axes
    ],
)
@pytest.mark.parametrize("mode", ["reflect", "constant"])
def test_dimension_matrix(data_shape, kernel_shape, axes, mode):
    data, kernel = make_arrays(data_shape, kernel_shape)
    assert_matches_scipy(data, kernel, mode=mode, axes=axes)


@pytest.mark.parametrize(
    ("data_shape", "kernel_shape"),
    [
        ((12, 11, 10), (2, 3, 4)),  # mixed even / odd per axis
        ((15,), (4,)),  # even
        ((9, 9), (2, 2)),  # even square
        ((9, 9), (5, 5)),  # odd square
    ],
)
@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest"])
def test_even_and_odd_kernel_sizes(data_shape, kernel_shape, mode):
    # Kernel centring is ``m // 2``, which differs for even vs odd sizes.
    data, kernel = make_arrays(data_shape, kernel_shape)
    assert_matches_scipy(data, kernel, mode=mode)


@pytest.mark.parametrize("cval", [0.0, 1.0, -2.5, 3.7])
def test_constant_cval(cval):
    data, kernel = make_arrays((7, 8), (3, 4))
    assert_matches_scipy(data, kernel, mode="constant", cval=cval)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("origin", [-1, 0, 1, (1, -1), (-2, 2)])
def test_origin_matches_scipy(mode, origin):
    # A scalar or per-axis origin shifts the kernel centre (m // 2 + origin) exactly like ndimage.
    data, kernel = make_arrays((11, 12), (5, 5))
    assert_matches_scipy(data, kernel, mode=mode, origin=origin)


@pytest.mark.parametrize("origin", [2, -3])  # size-4 kernel range is -2 <= origin <= 1
def test_origin_out_of_range_raises(origin):
    data, kernel = make_arrays((9, 9), (4, 4))
    with pytest.raises(ValueError, match="origin"):
        convolve(data, kernel, origin=origin)


def test_origin_non_integer_raises():
    data, kernel = make_arrays((9, 9), (3, 3))
    with pytest.raises(TypeError, match="origin"):
        convolve(data, kernel, origin=1.5)  # type: ignore[arg-type]  # deliberately invalid


def test_origin_sequence_length_mismatch_raises():
    data, kernel = make_arrays((9, 9), (3, 3))
    with pytest.raises(ValueError, match="origin"):
        convolve(data, kernel, origin=(0, 0, 0))


def test_ignore_mode_matches_scipy_zero():
    # mode="ignore" without normalization is zero-padding, i.e. scipy's constant cval=0.
    data, kernel = make_arrays((7, 8), (3, 4))
    expected = ndi.convolve(data, kernel, mode="constant", cval=0.0, axes=(0, 1))
    result = convolve(data, kernel, mode="ignore")
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


@pytest.mark.parametrize(
    ("data_shape", "kernel_shape", "axes"),
    [((40,), (7,), None), ((9, 8), (3, 4), None), ((6, 7, 8), (3, 3, 3), None)],
)
def test_ignore_normalize_matches_ndimage_manual(data_shape, kernel_shape, axes):
    """mode="ignore" + normalize=True == manual ndimage zero-pad normalization.

    With no invalid_mask, edgeless computes conv(data, k) / conv(valid, k) with valid all-ones
    inside the array and zero outside -- exactly ndimage.convolve(..., mode="constant", cval=0)
    for both the data and an all-ones weight map. A non-negative kernel keeps the denominator
    away from zero (no NaN, no negative-weight warning).
    """
    rng = np.random.default_rng(0)
    data = rng.standard_normal(data_shape)
    kernel = rng.random(kernel_shape)
    if axes is None:
        axes = tuple(range(data.ndim - kernel.ndim, data.ndim))

    numerator = ndi.convolve(data, kernel, mode="constant", cval=0.0, axes=axes)
    weights = ndi.convolve(np.ones_like(data), kernel, mode="constant", cval=0.0, axes=axes)
    expected = numerator / weights

    result = convolve(data, kernel, axes=axes, mode="ignore", normalize=True)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_kernel_larger_than_data(mode):
    data, kernel = make_arrays((4,), (7,))
    assert_matches_scipy(data, kernel, mode=mode)


@pytest.mark.parametrize("mode", ["reflect", "constant", "wrap"])
def test_size_one_kernel_axis(mode):
    # edgeless squeezes size-1 kernel axes; scipy handles the full kernel. They must agree.
    data, kernel = make_arrays((6, 7, 8), (3, 1, 3))
    assert_matches_scipy(data, kernel, mode=mode, axes=(0, 1, 2))


def test_scalar_kernel():
    # A kernel that is size-1 on every axis collapses to edgeless's scalar (scaling) path.
    data, kernel = make_arrays((6, 7, 8), (1, 1, 1))
    assert_matches_scipy(data, kernel, mode="constant", axes=(0, 1, 2))


def test_float32_dtype_preserved():
    data, kernel = make_arrays((20, 20), (5, 5), dtype=np.float32)
    result = convolve(data, kernel, mode="reflect")
    assert result.dtype == np.float32

    # Compare against a float64 scipy reference at float32 tolerance.
    expected = ndi.convolve(data.astype(np.float64), kernel.astype(np.float64), mode="reflect", axes=(0, 1))
    np.testing.assert_allclose(result, expected, rtol=F32_RTOL, atol=F32_ATOL)


def test_float64_dtype_preserved():
    data, kernel = make_arrays((20, 20), (5, 5))
    result = convolve(data, kernel, mode="reflect")
    assert result.dtype == np.float64


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.int16])
@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "mirror", "wrap"])
def test_integer_input_matches_scipy_after_rounding(dtype, mode):
    """Integer input: scipy keeps the integer dtype (truncating), edgeless returns floats.

    With an integer kernel the exact convolution is an integer, which scipy returns exactly.
    edgeless computes it in float (float64, or float32 for dtypes that fit, e.g. int16) with a
    tiny FFT round-off, so rounding its output to the nearest integer recovers that exact
    value and must equal scipy's output. (Truncating edgeless's output would not: FFT round-off
    can turn an exact ``5`` into ``4.999...``; scipy truncates a value that is already exact.)
    """
    rng = np.random.default_rng(0)
    data = rng.integers(-10, 11, size=(7, 8, 9)).astype(dtype)
    kernel = rng.integers(-3, 4, size=(3, 3, 3)).astype(dtype)
    axes = (0, 1, 2)

    expected = ndi.convolve(data, kernel, mode=mode, cval=0, axes=axes)
    result = convolve(data, kernel, axes=axes, mode=mode)

    assert expected.dtype == dtype  # scipy preserves the integer dtype
    assert result.dtype == np.result_type(dtype, np.float32)  # edgeless always produces floats
    np.testing.assert_array_equal(np.round(result).astype(dtype), expected)


def test_chunking_preserves_result():
    data, kernel = make_arrays((3, 4, 5, 6, 7), (3, 3, 3))
    axes = (2, 3, 4)

    # chunk_bytes=1 forces one slice per chunk, exercising the full chunk loop.
    chunked = assert_matches_scipy(data, kernel, mode="reflect", axes=axes, chunk_bytes=1)
    unchunked = convolve(data, kernel, axes=axes, mode="reflect")
    np.testing.assert_allclose(chunked, unchunked, rtol=F64_RTOL, atol=F64_ATOL)


@pytest.mark.parametrize("workers", [1, 2])
def test_workers(workers):
    data, kernel = make_arrays((6, 7, 8), (3, 3, 3))
    assert_matches_scipy(data, kernel, mode="nearest", workers=workers)


def test_axes_order_is_respected():
    """Pin edgeless's order-respecting ``axes`` semantics (kernel axis ``i`` -> ``axes[i]``).

    scipy instead ignores the order (it sorts ``axes``), so the two only agree out of the
    box when ``axes`` is sorted. This pins edgeless's order-respecting behaviour as intended:
    a permuted ``axes`` on edgeless equals scipy with the kernel transposed to the sorted axes.
    """
    data, kernel = make_arrays((4, 5, 6, 7), (2, 3, 4))
    axes = (2, 0, 3)  # kernel axis 0->data 2, axis 1->data 0, axis 2->data 3

    result = convolve(data, kernel, axes=axes, mode="reflect")

    # Sorted axes are (0, 2, 3); the kernel axes applied there are 1, 0, 2 respectively.
    sorted_axes = tuple(sorted(axes))
    kernel_perm = tuple(axes.index(axis) for axis in sorted_axes)
    expected = ndi.convolve(data, np.transpose(kernel, kernel_perm), mode="reflect", axes=sorted_axes)
    np.testing.assert_allclose(result, expected, rtol=F64_RTOL, atol=F64_ATOL)

    # Document the divergence: scipy itself is insensitive to the order of `axes`.
    assert np.array_equal(
        ndi.convolve(data, kernel, mode="reflect", axes=(2, 0, 3)),
        ndi.convolve(data, kernel, mode="reflect", axes=(0, 2, 3)),
    )
