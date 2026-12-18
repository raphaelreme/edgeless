"""Subprocess worker that measures the peak memory of a single convolution call.

:mod:`benchmark.benchmark_convolution` spawns this worker once per (scenario, kernel size, method):
a fresh process means the reading is that method's own, free of allocations or heap fragmentation
left by a heavier method run earlier.

Memory is the peak *extra* resident memory during one cold call: a background thread samples the
process RSS (``/proc/self/statm``) while the call runs and we report ``peak - rss_before``. Sampling
the current RSS (rather than ``resource.getrusage``'s ``ru_maxrss`` high-water mark) is what lets a
small method register at all — the ~100 MB transient from importing numpy/scipy would
otherwise mask any smaller working set. Prints ``{"peak_bytes": int | null}`` to stdout.

Linux only: it relies on ``/proc/self/statm``; elsewhere the peak is reported as ``null``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from benchmark.dataset import SCENARIOS, make_problem
from benchmark.methods import build_methods

if TYPE_CHECKING:
    from collections.abc import Callable

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
_SAMPLE_INTERVAL = 0.0005  # seconds between RSS samples during the call


def _rss_bytes() -> int:
    """Current resident set size (bytes) from ``/proc/self/statm`` (field 2 = resident pages)."""
    return int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1]) * _PAGE_SIZE


def peak_call_bytes(call: Callable[[], np.ndarray]) -> int | None:
    """Peak extra RSS (bytes) during one call, or ``None`` where ``/proc/self/statm`` is unavailable."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--input-size", type=int, required=True)
    parser.add_argument("--kernel-size", type=int, required=True)
    parser.add_argument("--method", required=True, help="method label, e.g. 'edgeless.constant'")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--workers", type=int, default=-1, help="edgeless FFT threads (-1 = all cores)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    scenario = SCENARIOS[args.scenario]
    workers = None if args.workers < 0 else args.workers
    methods = {method.label: method for method in build_methods(scenario, workers)}
    method = methods[args.method]

    rng = np.random.default_rng(args.seed)
    data, kernel = make_problem(scenario, args.input_size, args.kernel_size, np.dtype(args.dtype), rng)

    peak_bytes = peak_call_bytes(lambda: method.fn(data, kernel))
    print(json.dumps({"peak_bytes": peak_bytes}))


if __name__ == "__main__":
    main()
