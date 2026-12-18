"""Plot the results of :mod:`benchmark.benchmark_convolution`.

Reads the JSON records and writes, per scenario under ``benchmark/images/``, a log-log
runtime-vs-kernel-size figure (``<scenario>.svg``) overlaying the method curves (coloured by library,
dashed by variant). When memory was recorded (``--memory``), a matching ``<scenario>_memory.svg`` is
also written.

Run:
    uv run python -m benchmark.plot_convolution
    uv run python -m benchmark.plot_convolution --scenarios 2d
"""

from __future__ import annotations

import argparse

from benchmark import core


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(core.RESULTS_DIR / "convolution.json"))
    parser.add_argument("--scenarios", default="all", help=f"comma list of {core.SCENARIOS} or 'all'")
    args = parser.parse_args()

    records = core.load_results(args.results)
    names = core.SCENARIOS if args.scenarios == "all" else args.scenarios.split(",")

    for name in names:
        subset = [record for record in records if record["scenario"] == name]
        if not subset:
            print(f"no records for scenario {name!r}")
            continue
        title = f"{name}  (input {subset[0]['input_shape']}, {subset[0]['dtype']})"
        out_path = core.IMAGES_DIR / f"{name}.svg"
        core.plot_scenario(subset, title, out_path)
        print(f"wrote {out_path}")

        if any(record.get("peak_bytes") is not None for record in subset):
            memory_path = core.IMAGES_DIR / f"{name}_memory.svg"
            core.plot_memory(subset, title, memory_path)
            print(f"wrote {memory_path}")


if __name__ == "__main__":
    main()
