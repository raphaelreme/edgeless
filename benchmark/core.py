"""Shared helpers for the ``edgeless`` runtime benchmarks.

Timing (warm-up + repeats), JSON IO, a generic log-log curve plot, and the subprocess peak-memory
sampler -- the pieces common to both benchmark suites. Each driver
(:mod:`benchmark.convolution_benchmark`, :mod:`benchmark.filter_benchmark`) writes flat JSON records
that its plotter (:mod:`benchmark.convolution_plot`, :mod:`benchmark.filter_plot`) reads back, so
timing and plotting never run in the same process.

Nothing here imports ``edgeless``: the scenario/method machinery lives in the suite-specific modules
(:mod:`benchmark.convolution_dataset`/:mod:`benchmark.convolution_methods` for convolution,
:mod:`benchmark.filter_dataset`/:mod:`benchmark.filter_methods` for filters), and this module only
handles timing, persistence, figures, and memory sampling.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
IMAGES_DIR = HERE / "images"

# The five study scenarios (input ndim / kernel ndim); see benchmark.convolution_dataset for the shapes.
SCENARIOS = ["1d", "2d", "3d", "batch1d", "batch2d"]

# Canonical legend order: the nine overlaid curves, grouped by library (constant, reflect, normalize).
METHOD_ORDER = [
    "signal_fft.constant",
    "signal_fft.reflect",
    "signal_fft.normalize",
    "ndimage.constant",
    "ndimage.reflect",
    "ndimage.normalize",
    "edgeless.constant",
    "edgeless.reflect",
    "edgeless.normalize",
]

# Colour encodes the library, line style encodes the boundary/variant, so related curves read as a
# group instead of seven unrelated colours.
LIBRARY_COLORS = {"signal_fft": "#7f7f7f", "ndimage": "#1f77b4", "edgeless": "#d62728"}
VARIANT_STYLES = {"constant": "-", "reflect": "--", "normalize": ":"}

# Filter benchmark encoding: one figure per filter overlays 3 dims x 2 libraries, so colour encodes
# the library (reusing LIBRARY_COLORS: blue ndimage, red edgeless) and the line style + marker encode
# the dimension -- the two curves of a given library share a colour and the dims read apart by style.
DIM_STYLES = {"1d": "-", "2d": "--", "3d": ":"}
DIM_MARKERS = {"1d": "o", "2d": "s", "3d": "^"}

# Legend order for the filter figures: the six ``library.dim`` curves, grouped by library.
FILTER_CURVE_ORDER = [f"{lib}.{dim}" for lib in ("edgeless", "ndimage") for dim in DIM_STYLES]

# Fixed y-axis limits (plotted units, log scale) so figures are directly comparable across runs,
# scenarios and machines. Runtime tops out at 1e4 ms to keep the early-stopped ``ndimage`` curves
# (which climb to the few-second ``--max-time`` cap) on-scale; memory spans the 10 MB to 1 GB range.
RUNTIME_YLIM_MS = (1e0, 1e4)
MEMORY_YLIM_MB = (1e0, 1e3)

# Filter suite: the two libraries sit within a narrow band (~67-98 MB), so pin memory to 10-200 MB
# to stop the log scale exaggerating a small gap. Runtime is left to autoscale.
FILTER_MEMORY_YLIM_MB = (50.0, 1000.0)


def time_callable(fn: Callable[[], np.ndarray], repeats: int) -> tuple[float, float, np.ndarray]:
    """Warm up ``fn`` once (absorbing FFT planning / allocation), then time ``repeats`` calls.

    Returns ``(mean_seconds, std_seconds, warmup_result)``; the warm-up result is returned so the
    caller can cheaply sanity-check the output without an extra call.
    """
    result = fn()  # Warm-up; also returned for the sanity check.
    timings = np.empty(repeats)
    for i in range(repeats):
        start = time.perf_counter()
        fn()
        timings[i] = time.perf_counter() - start
    return float(timings.mean()), float(timings.std()), result


_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
_SAMPLE_INTERVAL = 0.0005  # seconds between RSS samples during the call


def _rss_bytes() -> int:
    """Current resident set size (bytes) from ``/proc/self/statm`` (field 2 = resident pages)."""
    return int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1]) * _PAGE_SIZE


def peak_call_bytes(call: Callable[[], np.ndarray]) -> int | None:
    """Peak extra RSS (bytes) during one cold call, or ``None`` where ``/proc/self/statm`` is unavailable.

    A background thread samples the process RSS while ``call`` runs and we report ``peak - rss_before``.
    Sampling the current RSS (rather than ``resource.getrusage``'s ``ru_maxrss`` high-water mark) is
    what lets a small method register at all -- the ~100 MB transient from importing numpy/scipy would
    otherwise mask any smaller working set. Shared by both suites' memory workers; each runs this once
    in a fresh subprocess so a heavy method cannot pollute a later one's reading. Linux only.
    """
    if not sys.platform.startswith("linux"):
        return None

    stop = threading.Event()
    base = _rss_bytes()
    peak = base

    def sample() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, _rss_bytes())
            time.sleep(_SAMPLE_INTERVAL)

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        call()  # single cold call: its peak includes FFT planning and scratch buffers
        peak = max(peak, _rss_bytes())  # final reading, in case the sampler missed the very end
    finally:
        stop.set()
        sampler.join()
    return max(peak - base, 0)


def save_results(path: Path | str, records: list[dict]) -> None:
    """Write ``records`` to ``path`` as indented JSON, creating parent dirs as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def load_results(path: Path | str) -> list[dict]:
    """Load the JSON records written by :func:`save_results`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plot_metric(  # noqa: PLR0913
    records: list[dict],
    value_key: str,
    y_label: str,
    y_scale: float,
    title: str,
    out_path: Path | str,
    *,
    x_key: str = "kernel_size",
    x_label: str = "Kernel size (per convolved axis)",
    curve_key: str = "method",
    color_key: str = "library",
    color_map: dict[str, str] = LIBRARY_COLORS,
    style_key: str = "variant",
    style_map: dict[str, str] = VARIANT_STYLES,
    marker_key: str | None = None,
    marker_map: dict[str, str] | None = None,
    curve_order: Sequence[str] = METHOD_ORDER,
    y_limits: tuple[float, float] | None = None,
    legend_loc=None,
) -> None:
    """Overlay the ``value_key``-vs-``x_key`` curves of a set of records (log-log).

    Each distinct ``curve_key`` value is one curve; its colour comes from ``color_map[color_key]``
    and its line style from ``style_map[style_key]`` (so related curves read as a group instead of
    N unrelated colours). ``marker_key``/``marker_map`` optionally vary the marker per curve too (for
    a second categorical, e.g. the dimension); without them every curve uses ``"o"``. Records whose
    ``value_key`` is ``None`` (skipped, early-stopped, or not measured) are dropped. Curves are drawn
    in ``curve_order`` first, then any extras. ``y_scale`` converts the stored value to the plotted
    unit (e.g. ``1000`` s->ms, ``1e-6`` bytes->MB); ``y_limits`` fixes the y-axis range (plotted
    units) so figures line up across runs, ``None`` lets matplotlib autoscale.

    The defaults target the convolution suite (curve = ``method``, colour = ``library``, style =
    ``variant``, x = ``kernel_size``); the filter suite overrides them (curve = ``library.dim``,
    colour = ``library``, style + marker = ``dim``, x = ``param``).
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415 - optional at run time, only needed to plot.

    curves: dict[str, list[tuple[float, float]]] = {}
    meta: dict[str, tuple[str, str, str]] = {}
    for record in records:
        if record.get(value_key) is None:
            continue
        curves.setdefault(record[curve_key], []).append((record[x_key], record[value_key]))
        meta[record[curve_key]] = (record[color_key], record[style_key], record.get(marker_key, ""))

    fig, ax = plt.subplots(figsize=(7, 5))
    ordered = [c for c in curve_order if c in curves] + [c for c in curves if c not in curve_order]
    for curve in ordered:
        points = sorted(curves[curve])
        xs = [x for x, _ in points]
        ys = [y_scale * value for _, value in points]
        color, style, marker = meta[curve]
        ax.plot(
            xs,
            ys,
            marker=marker_map.get(marker, "o") if marker_map else "o",
            markersize=4,
            color=color_map.get(color),
            linestyle=style_map.get(style, "-"),
            label=curve,
        )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    if y_limits is not None:
        ax.set_ylim(*y_limits)

    ax.grid(visible=True, which="both", alpha=0.3)
    ax.legend(loc=legend_loc)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_scenario(records: list[dict], title: str, out_path: Path | str) -> None:
    """Runtime-vs-kernel-size figure for one convolution scenario (milliseconds)."""
    plot_metric(records, "mean_time", "Runtime (ms)", 1000.0, title, out_path, y_limits=RUNTIME_YLIM_MS)


def plot_memory(records: list[dict], title: str, out_path: Path | str) -> None:
    """Peak-memory-vs-kernel-size figure for one convolution scenario (megabytes)."""
    plot_metric(records, "peak_bytes", "Peak memory (MB)", 1e-6, title, out_path, y_limits=MEMORY_YLIM_MB)


def plot_filter_runtime(records: list[dict], x_label: str, title: str, out_path: Path | str) -> None:
    """Runtime-vs-param figure for one filter (milliseconds); 6 curves = 3 dims x 2 libraries."""
    _plot_filter(records, "mean_time", "Runtime (ms)", 1000.0, x_label, title, out_path)


def plot_filter_memory(records: list[dict], x_label: str, title: str, out_path: Path | str) -> None:
    """Peak-memory-vs-param figure for one filter (megabytes); 6 curves = 3 dims x 2 libraries."""
    _plot_filter(
        records, "peak_bytes", "Peak memory (MB)", 1e-6, x_label, title, out_path, y_limits=FILTER_MEMORY_YLIM_MB
    )


def _plot_filter(
    records: list[dict],
    value_key: str,
    y_label: str,
    y_scale: float,
    x_label: str,
    title: str,
    out_path: Path | str,
    y_limits: tuple[float, float] | None = None,
) -> None:
    """Filter-suite ``plot_metric`` call: curve = ``library.dim``, colour = library, style+marker = dim."""
    plot_metric(
        records,
        value_key,
        y_label,
        y_scale,
        title,
        out_path,
        x_key="param",
        x_label=x_label,
        curve_key="curve",
        color_key="library",
        color_map=LIBRARY_COLORS,
        style_key="dim",
        style_map=DIM_STYLES,
        marker_key="dim",
        marker_map=DIM_MARKERS,
        curve_order=FILTER_CURVE_ORDER,
        y_limits=y_limits,
    )
