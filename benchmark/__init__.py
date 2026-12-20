"""Runtime/memory benchmark suites for ``edgeless`` against scipy.

Two suites share the generic timing, persistence, plotting and memory-sampling helpers in
:mod:`benchmark.core`:

* **convolution** (:mod:`benchmark.convolution_benchmark`) -- ``edgeless.convolve`` vs
  ``scipy.signal``/``scipy.ndimage``, sweeping the kernel size.
* **filters** (:mod:`benchmark.filter_benchmark`) -- ``edgeless.gaussian_filter`` /
  ``uniform_filter`` vs their ``scipy.ndimage`` counterparts, sweeping the filter's natural knob.
"""
