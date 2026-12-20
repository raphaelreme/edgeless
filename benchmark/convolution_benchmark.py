"""Convolution runtime benchmark driver.

For each scenario the input is fixed and the kernel size is swept; every method is timed (warm-up +
repeats, averaged over ``--samples`` random problems) until its mean time exceeds ``--max-time``,
after which that method stops climbing while the cheaper ones continue. Flat JSON records are
written for :mod:`benchmark.convolution_plot`.

Run:
    uv run python -m benchmark.convolution_benchmark
    uv run python -m benchmark.convolution_benchmark --scenarios 2d --kernel-sizes 3,9,33 --samples 1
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
from benchmark.convolution_dataset import SCENARIOS, Scenario, array_shape, make_problem
from benchmark.convolution_methods import Method, build_methods


@dataclass(frozen=True)
class Config:
    """Timing configuration shared across every scenario of a run."""

    samples: int
    repeats: int
    max_time: float
    workers: int | None
    dtype: np.dtype
    seed: int
    memory: bool


def measure_peak_bytes(
    scenario: Scenario, input_size: int, kernel_size: int, method_label: str, config: Config
) -> int | None:
    """Peak memory (bytes) of one call, measured in a fresh subprocess (see benchmark.convolution_memory_worker)."""
    cmd = [
        sys.executable, "-m", "benchmark.convolution_memory_worker",
        "--scenario", scenario.name,
        "--input-size", str(input_size),
        "--kernel-size", str(kernel_size),
        "--method", method_label,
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


def measure_method(method: Method, problems: list[tuple[np.ndarray, np.ndarray]], repeats: int) -> dict:
    """Time ``method`` over each problem (warm-up + repeats) and average; record failures as skipped."""
    means: list[float] = []
    stds: list[float] = []
    try:
        for data, kernel in problems:
            mean, std, _ = core.time_callable(functools.partial(method.fn, data, kernel), repeats)
            means.append(mean)
            stds.append(std)
    except Exception as err:  # noqa: BLE001 - a backend that cannot handle a case is recorded, not fatal
        return {"skipped": True, "error": f"{type(err).__name__}: {err}", "mean_time": None, "std_time": None}
    return {"skipped": False, "error": None, "mean_time": float(np.mean(means)), "std_time": float(np.mean(stds))}


def run_scenario(
    scenario: Scenario, kernel_sizes: list[int], input_size: int, config: Config, rng: np.random.Generator
) -> list[dict]:
    """Sweep the kernel sizes for one scenario, applying per-method early-stop above ``max_time``."""
    records: list[dict] = []
    methods = build_methods(scenario, config.workers)
    stopped: set[str] = set()
    input_shape = list(array_shape(scenario, input_size))
    print(f"\n====== scenario {scenario.name}  input={input_shape}  dtype={config.dtype} ======")

    for kernel_size in sorted(kernel_sizes):
        if kernel_size > input_size:
            continue
        problems = [make_problem(scenario, input_size, kernel_size, config.dtype, rng) for _ in range(config.samples)]
        for method in methods:
            if method.label in stopped:
                continue
            outcome = measure_method(method, problems, config.repeats)
            peak_bytes = None
            if config.memory and not outcome["skipped"]:
                peak_bytes = measure_peak_bytes(scenario, input_size, kernel_size, method.label, config)
            records.append(
                {
                    "scenario": scenario.name,
                    "method": method.label,
                    "library": method.library,
                    "variant": method.variant,
                    "kernel_size": kernel_size,
                    "input_size": input_size,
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
                print(f"  skip {method.label:18s} k={kernel_size:<5d} {outcome['error']}")
                continue
            memory = "" if peak_bytes is None else f"  {peak_bytes / 1e6:8.1f} MB"
            print(f"  {method.label:25s} k={kernel_size:<5d} {1000 * outcome['mean_time']:9.2f} ms{memory}")
            if outcome["mean_time"] > config.max_time:
                stopped.add(method.label)
                print(f"  stop {method.label} at k={kernel_size} ({outcome['mean_time']:.3g}s > {config.max_time}s)")
    return records


def warmup(config: Config) -> None:
    """Untimed one-off warm-up: run each backend once on a tiny problem before any measurement.

    ``time_callable``'s per-call warm-up absorbs per-transform FFT planning, but it cannot cover the
    *process* cold-start that inflates only the very first measured point -- CPU frequency (turbo)
    ramp, thread-pool creation, scipy.fft init -- because that point's own warm-up *is* the cold
    call. One small call per backend here pushes the process past that ramp first (failures ignored).
    """
    rng = np.random.default_rng(config.seed)
    data, kernel = make_problem(SCENARIOS["2d"], 32, 5, config.dtype, rng)
    for method in build_methods(SCENARIOS["2d"], config.workers):
        with contextlib.suppress(Exception):  # a backend that cannot warm up is irrelevant here
            method.fn(data, kernel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", default="all", help=f"comma list of {core.SCENARIOS} or 'all'")
    parser.add_argument("--kernel-sizes", default=None, help="comma list overriding the per-scenario kernel sweep")
    parser.add_argument("--input-size", type=int, default=None, help="override the fixed input extent per conv axis")
    parser.add_argument("--samples", type=int, default=3, help="random problems averaged per kernel size")
    parser.add_argument("--repeats", type=int, default=3, help="timed repeats per problem")
    parser.add_argument("--max-time", type=float, default=2.0, help="stop a method once its mean exceeds this (s)")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--workers", type=int, default=None, help="edgeless FFT threads (default: all cores)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory", action="store_true", help="also record peak memory (one subprocess per point)")
    parser.add_argument("--out", default=str(core.RESULTS_DIR / "convolution.json"))
    args = parser.parse_args()

    names = core.SCENARIOS if args.scenarios == "all" else args.scenarios.split(",")
    config = Config(
        args.samples, args.repeats, args.max_time, args.workers, np.dtype(args.dtype), args.seed, memory=args.memory
    )
    rng = np.random.default_rng(args.seed)

    warmup(config)  # once per process, before any timing (see warmup docstring)

    records: list[dict] = []
    for name in names:
        scenario = SCENARIOS[name]
        if args.kernel_sizes:
            kernel_sizes = [int(k) for k in args.kernel_sizes.split(",")]
        else:
            kernel_sizes = list(scenario.kernel_sizes)
        input_size = args.input_size or scenario.input_size
        records += run_scenario(scenario, kernel_sizes, input_size, config, rng)

    core.save_results(args.out, records)
    print(f"\nSaved {len(records)} records to {args.out}")


if __name__ == "__main__":
    main()
