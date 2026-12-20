"""Subprocess worker that measures the peak memory of a single convolution call.

:mod:`benchmark.convolution_benchmark` spawns this worker once per (scenario, kernel size, method):
a fresh process means the reading is that method's own, free of allocations or heap fragmentation
left by a heavier method run earlier. The RSS-sampling itself lives in
:func:`benchmark.core.peak_call_bytes` (shared with the filter suite's worker); this module just
builds the convolution problem/method and prints ``{"peak_bytes": int | null}`` to stdout.

Linux only: it relies on ``/proc/self/statm``; elsewhere the peak is reported as ``null``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from benchmark.convolution_dataset import SCENARIOS, make_problem
from benchmark.convolution_methods import build_methods
from benchmark.core import peak_call_bytes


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
