"""edgeless: a fast, FFT-based N-D convolution that handles the outside of your data properly.

Eight public functions, re-exported here:

* :func:`edgeless.convolve.convolve` -- a "same"-size N-D convolution matching
  ``scipy.ndimage.convolve`` on its boundary modes, computed with FFTs (so the cost barely depends
  on the kernel size) in memory-bounded, multithreaded blocks over the axes that are not convolved.
* :func:`edgeless.convolve.correlate` -- the cross-correlation counterpart (a convolution with a
  reversed kernel), matching ``scipy.ndimage.correlate``.
* :func:`edgeless.separable.separable_convolve` -- a separable N-D convolution (one 1-D ``convolve``
  per axis), the engine for any separable filter.
* :func:`edgeless.separable.separable_correlate` -- the separable cross-correlation counterpart (one
  1-D ``correlate`` per axis).
* :func:`edgeless.filters.gaussian_filter` -- a separable Gaussian filter layered on top, roughly
  the ``scipy.ndimage.gaussian_filter`` interface.
* :func:`edgeless.filters.uniform_filter` -- a separable uniform (box / moving-average) filter,
  roughly the ``scipy.ndimage.uniform_filter`` interface.
* :func:`edgeless.filters.gaussian_laplace` -- an N-D Laplacian of Gaussian (sum of order-2 Gaussian
  derivatives), roughly the ``scipy.ndimage.gaussian_laplace`` interface, with a separable (default)
  and a faster single-convolution implementation.
* :func:`edgeless.filters.gaussian_gradient_magnitude` -- an N-D gradient magnitude of a Gaussian
  (root of the summed squared order-1 Gaussian derivatives), roughly the
  ``scipy.ndimage.gaussian_gradient_magnitude`` interface.

On top of ndimage, :func:`convolve` adds:

* ``mode='ignore'`` (the default): the outside of the array is not data. With ``normalize=False``
  this is plain zero padding; with ``normalize=True`` the border is ignored and re-weighted
  instead of darkened.
* ``normalize=True``: divide each output by the sum of the kernel weights landing on valid samples
  (not the ignored outside, not masked samples).
* ``invalid_mask``: ignore holes, NaNs or saturated samples and fill them from their valid
  neighbours (use with ``normalize=True``).

>>> import numpy as np
>>> from edgeless import convolve, gaussian_filter
>>> image = 1.0 + np.random.default_rng(0).random((256, 256))
>>> yy, xx = np.ogrid[-7:8, -7:8]
>>> disk = (yy**2 + xx**2 <= 7.0**2).astype(float)
>>> blurred = convolve(image, disk, normalize=True)  # border-aware disk blur
>>> smoothed = gaussian_filter(image, sigma=5.0)  # border-aware Gaussian blur
"""

import importlib.metadata

from edgeless.convolve import convolve, correlate
from edgeless.filters import gaussian_filter, gaussian_gradient_magnitude, gaussian_laplace, uniform_filter
from edgeless.separable import separable_convolve, separable_correlate

__all__ = [
    "convolve",
    "correlate",
    "gaussian_filter",
    "gaussian_gradient_magnitude",
    "gaussian_laplace",
    "separable_convolve",
    "separable_correlate",
    "uniform_filter",
]
__version__ = importlib.metadata.version("edgeless")
