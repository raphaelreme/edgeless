"""Plot the results of :mod:`benchmark.filter_benchmark`.

Reads the JSON records and writes, per filter under ``benchmark/images/``, a log-log
runtime-vs-param figure (``filter_<name>.svg``) overlaying the six curves (3 dims x 2 libraries:
colour = dimension, solid = edgeless, dashed = ndimage). When memory was recorded (``--memory``), a
matching ``filter_<name>_memory.svg`` is also written.

Run:
    uv run python -m benchmark.filter_plot
    uv run python -m benchmark.filter_plot --filters gaussian
"""

from __future__ import annotations

import argparse

from benchmark import core
from benchmark.filter_dataset import FILTERS

# The x-axis is the filter's natural knob (per filtered axis).
X_LABELS = {
    "gaussian": "sigma (per axis)",
    "uniform": "box size (per axis)",
    "gaussian_laplace": "sigma (per axis)",
    "gaussian_gradient_magnitude": "sigma (per axis)",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(core.RESULTS_DIR / "filters.json"))
    parser.add_argument("--filters", default="all", help=f"comma list of {list(FILTERS)} or 'all'")
    args = parser.parse_args()

    records = core.load_results(args.results)
    names = FILTERS if args.filters == "all" else args.filters.split(",")

    for name in names:
        subset = [record for record in records if record["filter"] == name]
        if not subset:
            print(f"no records for filter {name!r}")
            continue
        x_label = X_LABELS.get(name, "param (per axis)")
        title = f"{name}_filter  ({subset[0]['dtype']}, matched reflect)"
        out_path = core.IMAGES_DIR / f"filter_{name}.svg"
        core.plot_filter_runtime(subset, x_label, title, out_path)
        print(f"wrote {out_path}")

        if any(record.get("peak_bytes") is not None for record in subset):
            memory_path = core.IMAGES_DIR / f"filter_{name}_memory.svg"
            core.plot_filter_memory(subset, x_label, title, memory_path)
            print(f"wrote {memory_path}")


if __name__ == "__main__":
    main()
