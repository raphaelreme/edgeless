"""Subprocess worker that measures the peak memory of a single filter call.

:mod:`benchmark.filter_benchmark` spawns this worker once per (filter, dimension, param, library):
a fresh process means the reading is that call's own, free of allocations or heap fragmentation left
by a heavier call run earlier. The RSS-sampling lives in :func:`benchmark.core.peak_call_bytes`
(shared with the convolution worker); this module just builds the filter input/method and prints
``{"peak_bytes": int | null}`` to stdout.

Linux only: it relies on ``/proc/self/statm``; elsewhere the peak is reported as ``null``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from benchmark.core import peak_call_bytes
from benchmark.filter_dataset import DIMS, conv_axes, make_data
from benchmark.filter_methods import build_filter_methods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--filter", required=True, help="'gaussian', 'uniform' or 'gaussian_laplace'")
    parser.add_argument("--dim", required=True, help="'1d', '2d' or '3d'")
    parser.add_argument("--param", type=float, required=True, help="sigma (gaussian[_laplace]) or size (uniform)")
    parser.add_argument("--library", required=True, help="'edgeless' or 'ndimage'")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--workers", type=int, default=-1, help="edgeless FFT threads (-1 = all cores)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dim = DIMS[args.dim]
    workers = None if args.workers < 0 else args.workers
    methods = {method.library: method for method in build_filter_methods(args.filter, workers)}
    method = methods[args.library]
    axes = conv_axes(dim)

    rng = np.random.default_rng(args.seed)
    data = make_data(dim, np.dtype(args.dtype), rng)

    peak_bytes = peak_call_bytes(lambda: method.fn(data, args.param, axes))
    print(json.dumps({"peak_bytes": peak_bytes}))


if __name__ == "__main__":
    main()
