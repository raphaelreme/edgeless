"""Shared helpers for the ``edgeless`` runtime benchmark.

Timing (warm-up + repeats), JSON IO, and a convolution-aware runtime-vs-kernel-size plot. The
driver (:mod:`benchmark.benchmark_convolution`) writes flat JSON records that the plotter
(:mod:`benchmark.plot_convolution`) reads back, so timing and plotting never run in the same
process.

Nothing here imports ``edgeless``: the scenario/method machinery lives in :mod:`benchmark.methods`
and :mod:`benchmark.dataset`, and this module only handles timing, persistence, and figures.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
IMAGES_DIR = HERE / "images"

# The five study scenarios (input ndim / kernel ndim); see benchmark.dataset for the shapes.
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

# Fixed y-axis limits (plotted units, log scale) so figures are directly comparable across runs,
# scenarios and machines. Runtime tops out at 1e4 ms to keep the early-stopped ``ndimage`` curves
# (which climb to the few-second ``--max-time`` cap) on-scale; memory spans the 10 MB to 1 GB range.
RUNTIME_YLIM_MS = (1e0, 1e4)
MEMORY_YLIM_MB = (1e0, 1e3)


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


def save_results(path: Path | str, records: list[dict]) -> None:
    """Write ``records`` to ``path`` as indented JSON, creating parent dirs as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def load_results(path: Path | str) -> list[dict]:
    """Load the JSON records written by :func:`save_results`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plot_metric(
    records: list[dict],
    value_key: str,
    y_label: str,
    y_scale: float,
    title: str,
    out_path: Path | str,
    y_limits: tuple[float, float] | None = None,
    legend_loc=None,
) -> None:
    """Overlay the methods' ``value_key``-vs-kernel-size curves for one scenario (log-log).

    ``records`` are the (already scenario-filtered) rows; those whose ``value_key`` is ``None``
    (skipped, early-stopped, or not measured) are dropped. Curves are drawn in :data:`METHOD_ORDER`,
    coloured by library and dashed by variant. ``y_scale`` converts the stored value to the plotted
    unit (e.g. ``1000`` s->ms, ``1e-6`` bytes->MB). ``y_limits`` fixes the y-axis range (in plotted
    units) so figures line up across runs; ``None`` lets matplotlib autoscale.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415 - optional at run time, only needed to plot.

    curves: dict[str, list[tuple[int, float]]] = {}
    meta: dict[str, tuple[str, str]] = {}
    for record in records:
        if record.get(value_key) is None:
            continue
        curves.setdefault(record["method"], []).append((record["kernel_size"], record[value_key]))
        meta[record["method"]] = (record["library"], record["variant"])

    fig, ax = plt.subplots(figsize=(7, 5))
    ordered = [m for m in METHOD_ORDER if m in curves] + [m for m in curves if m not in METHOD_ORDER]
    for method in ordered:
        points = sorted(curves[method])
        xs = [size for size, _ in points]
        ys = [y_scale * value for _, value in points]
        library, variant = meta[method]
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=4,
            color=LIBRARY_COLORS.get(library),
            linestyle=VARIANT_STYLES.get(variant, "-"),
            label=method,
        )

    ax.set_title(title)
    ax.set_xlabel("Kernel size (per convolved axis)")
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
    """Runtime-vs-kernel-size figure for one scenario (milliseconds)."""
    plot_metric(records, "mean_time", "Runtime (ms)", 1000.0, title, out_path, y_limits=RUNTIME_YLIM_MS)


def plot_memory(records: list[dict], title: str, out_path: Path | str) -> None:
    """Peak-memory-vs-kernel-size figure for one scenario (megabytes)."""
    plot_metric(records, "peak_bytes", "Peak memory (MB)", 1e-6, title, out_path, y_limits=MEMORY_YLIM_MB)
