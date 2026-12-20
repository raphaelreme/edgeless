"""Filter runtime/memory benchmark driver (edgeless vs scipy.ndimage).

For each filter (``gaussian`` / ``uniform``) and each dimension (1-D / 2-D / 3-D) the input is fixed
(equal element count per dimension, see :mod:`benchmark.filter_dataset`) and the filter's natural
knob is swept -- ``sigma`` for the Gaussian, ``size`` for the box. Both libraries are timed on the
identical ``mode='reflect'`` computation (warm-up + repeats, averaged over ``--samples`` random
inputs) until the mean exceeds ``--max-time``, after which that library stops climbing while the
cheaper one continues. A one-time ``allclose`` check confirms the two libraries agree. Flat JSON
records are written for :mod:`benchmark.filter_plot`.

Run:
    uv run python -m benchmark.filter_benchmark --memory
    uv run python -m benchmark.filter_benchmark --filters gaussian --dims 2d --params 2,8 --samples 1
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

from benchmark import core
from benchmark.filter_dataset import (
    DIMS,
    FILTERS,
    FilterDim,
    array_shape,
    conv_axes,
    kernel_size,
    make_data,
    param_sweep,
)
from benchmark.filter_methods import FilterMethod, build_filter_methods

# allclose (rtol, atol) for the edgeless-vs-ndimage sanity check, matching tests/ (float32 is looser).
_TOLERANCES = {"float32": (1e-3, 1e-4), "float64": (1e-6, 1e-9)}


@dataclass(frozen=True)
class Config:
    """Timing configuration shared across every (filter, dimension) of a run."""

    samples: int
    repeats: int
    max_time: float
    workers: int | None
    dtype: np.dtype
    seed: int
    memory: bool


def measure_peak_bytes(filter_name: str, dim: FilterDim, param: float, library: str, config: Config) -> int | None:
    """Peak memory (bytes) of one call, measured in a fresh subprocess (see benchmark.filter_memory_worker)."""
    cmd = [
        sys.executable, "-m", "benchmark.filter_memory_worker",
        "--filter", filter_name,
        "--dim", dim.name,
        "--param", repr(float(param)),
        "--library", library,
        "--dtype", str(config.dtype),
        "--workers", str(config.workers if config.workers is not None else -1),
        "--seed", str(config.seed),
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603 - args are built here, not user input
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)["peak_bytes"]
    except (ValueError, KeyError):
        return None


def measure_method(
    method: FilterMethod, inputs: list[np.ndarray], param: float, axes: tuple[int, ...], repeats: int
) -> tuple[dict, np.ndarray | None]:
    """Time ``method`` over each input (warm-up + repeats) and average; also return the first warm-up result.

    The warm-up result (the first input's output) is handed back so the caller can cross-check the two
    libraries agree without an extra call. Failures are recorded as skipped (and return ``None``).
    """
    means: list[float] = []
    stds: list[float] = []
    first_result: np.ndarray | None = None
    try:
        for data in inputs:
            mean, std, result = core.time_callable(functools.partial(method.fn, data, param, axes), repeats)
            means.append(mean)
            stds.append(std)
            if first_result is None:
                first_result = result
    except Exception as err:  # noqa: BLE001 - a backend that cannot handle a case is recorded, not fatal
        outcome = {"skipped": True, "error": f"{type(err).__name__}: {err}", "mean_time": None, "std_time": None}
        return outcome, None
    outcome = {"skipped": False, "error": None, "mean_time": float(np.mean(means)), "std_time": float(np.mean(stds))}
    return outcome, first_result


def run_case(
    filter_name: str, dim: FilterDim, params: list[float], config: Config, rng: np.random.Generator
) -> list[dict]:
    """Sweep the params for one (filter, dimension), applying per-library early-stop above ``max_time``."""
    records: list[dict] = []
    methods = build_filter_methods(filter_name, config.workers)
    stopped: set[str] = set()
    axes = conv_axes(dim)
    input_shape = list(array_shape(dim))
    rtol, atol = _TOLERANCES[str(config.dtype)]
    print(f"\n====== {filter_name}  {dim.name}  input={input_shape}  dtype={config.dtype} ======")

    for param in sorted(params):
        # No extent guard: a kernel larger than the axis is fine (reflect folds the signal), both
        # libraries handle it and still agree, so the full sweep runs for every dimension. Only the
        # per-library runtime early-stop below trims the (slow) tail.
        k = kernel_size(filter_name, param)
        inputs = [make_data(dim, config.dtype, rng) for _ in range(config.samples)]
        warmups: dict[str, np.ndarray] = {}
        for method in methods:
            if method.library in stopped:
                continue
            outcome, result = measure_method(method, inputs, param, axes, config.repeats)
            if result is not None:
                warmups[method.library] = result
            peak_bytes = None
            if config.memory and not outcome["skipped"]:
                peak_bytes = measure_peak_bytes(filter_name, dim, param, method.library, config)
            records.append(
                {
                    "filter": filter_name,
                    "dim": dim.name,
                    "conv_ndim": dim.conv_ndim,
                    "library": method.library,
                    "curve": f"{method.library}.{dim.name}",
                    "param": param,
                    "kernel_size": k,
                    "batch": dim.batch,
                    "extent": dim.extent,
                    "input_shape": input_shape,
                    "samples": config.samples,
                    "repeats": config.repeats,
                    "workers": config.workers,
                    "dtype": str(config.dtype),
                    "peak_bytes": peak_bytes,
                    **outcome,
                }
            )
            if outcome["skipped"]:
                print(f"  skip {method.library:10s} p={param:<7g} {outcome['error']}")
                continue
            memory = "" if peak_bytes is None else f"  {peak_bytes / 1e6:8.1f} MB"
            print(f"  {method.library:10s} p={param:<7g} k={k:<5d} {1000 * outcome['mean_time']:9.2f} ms{memory}")
            if outcome["mean_time"] > config.max_time:
                stopped.add(method.library)
                print(f"  stop {method.library} at p={param:g} ({outcome['mean_time']:.3g}s > {config.max_time}s)")

        if (
            "edgeless" in warmups
            and "ndimage" in warmups
            and not np.allclose(warmups["edgeless"], warmups["ndimage"], rtol=rtol, atol=atol)
        ):
            print(f"  WARNING: edgeless != ndimage at {filter_name} {dim.name} p={param:g} (matched mode mismatch)")
    return records


def warmup(config: Config) -> None:
    """Untimed one-off warm-up: run each filter/library once on a tiny input before any measurement.

    ``time_callable``'s per-call warm-up absorbs per-transform FFT planning, but it cannot cover the
    *process* cold-start that inflates only the very first measured point -- CPU frequency (turbo)
    ramp, thread-pool creation, scipy.fft init -- because that point's own warm-up *is* the cold
    call. One small call per filter/library here pushes the process past that ramp first (failures
    ignored).
    """
    rng = np.random.default_rng(config.seed)
    data = rng.standard_normal((2, 64, 64)).astype(config.dtype)
    for filter_name in FILTERS:
        for method in build_filter_methods(filter_name, config.workers):
            with contextlib.suppress(Exception):  # a backend that cannot warm up is irrelevant here
                method.fn(data, 2.0, (1, 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--filters", default="all", help=f"comma list of {list(FILTERS)} or 'all'")
    parser.add_argument("--dims", default="all", help=f"comma list of {list(DIMS)} or 'all'")
    parser.add_argument("--params", default=None, help="comma list overriding the per-filter sweep")
    parser.add_argument("--samples", type=int, default=3, help="random inputs averaged per param")
    parser.add_argument("--repeats", type=int, default=3, help="timed repeats per input")
    parser.add_argument("--max-time", type=float, default=2.0, help="stop a library once its mean exceeds this (s)")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--workers", type=int, default=None, help="edgeless FFT threads (default: all cores)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory", action="store_true", help="also record peak memory (one subprocess per point)")
    parser.add_argument("--out", default=str(core.RESULTS_DIR / "filters.json"))
    args = parser.parse_args()

    filters = FILTERS if args.filters == "all" else tuple(args.filters.split(","))
    dim_names = list(DIMS) if args.dims == "all" else args.dims.split(",")
    config = Config(
        args.samples, args.repeats, args.max_time, args.workers, np.dtype(args.dtype), args.seed, args.memory
    )
    rng = np.random.default_rng(args.seed)

    records: list[dict] = []
    for filter_name in filters:
        params = [float(p) for p in args.params.split(",")] if args.params else list(param_sweep(filter_name))
        for name in dim_names:
            records += run_case(filter_name, DIMS[name], params, config, rng)

    core.save_results(args.out, records)
    print(f"\nSaved {len(records)} records to {args.out}")


if __name__ == "__main__":
    main()
