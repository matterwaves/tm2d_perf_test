#!/usr/bin/env python3
"""Plot JSON result files produced by benchmark.py."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot TM2D benchmark results.")
    parser.add_argument("json_files", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path,
                        help="save instead of displaying")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--total_time", "--total-time", action="store_true",
                        help="plot total time instead of run time")
    return parser.parse_args()


def load_times(path: Path, metric_key: str) -> list[float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    times = data.get(metric_key, [])
    if not times:
        raise ValueError(f"no {metric_key} values in {path}")
    if not all(isinstance(value, (int, float)) for value in times):
        raise ValueError(f"invalid {metric_key} in {path}")
    return [float(value) for value in times]


def main() -> int:
    args = parse_args()
    metric_key = "total_times_seconds" if args.total_time else "run_times_seconds"
    metric_label = "Total time" if args.total_time else "Run time"
    all_times = [load_times(path, metric_key) for path in args.json_files]
    multiple = len(args.json_files) > 1
    figure, axes = plt.subplots(1, 2 if multiple else 1,
                                figsize=(14 if multiple else 8, 5),
                                squeeze=False)
    scatter_axis = axes[0, 0]
    for path, times in zip(args.json_files, all_times):
        scatter_axis.scatter(range(1, len(times) + 1), times, label=path.name)
    scatter_axis.set_xlabel("Trial number")
    scatter_axis.set_ylabel(f"{metric_label} (s)")
    scatter_axis.set_title("Individual trials")
    scatter_axis.grid(alpha=0.25)
    scatter_axis.legend()

    if multiple:
        summary_axis = axes[0, 1]
        conditions = list(range(1, len(all_times) + 1))
        means = [statistics.fmean(times) for times in all_times]
        deviations = [statistics.stdev(times) if len(times) > 1 else 0.0
                      for times in all_times]
        summary_axis.errorbar(conditions, means, yerr=deviations,
                              fmt="o", capsize=5, linestyle="none")
        summary_axis.set_xticks(conditions)
        summary_axis.set_xticklabels([path.name for path in args.json_files],
                                     rotation=30, ha="right")
        summary_axis.set_xlabel("Condition")
        summary_axis.set_ylabel(f"Mean {metric_label.lower()} (s)")
        summary_axis.set_title("Mean ± sample standard deviation")
        summary_axis.grid(axis="y", alpha=0.25)

    figure.suptitle(" | ".join(path.name for path in args.json_files))
    figure.tight_layout()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved plot to {args.output}")
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
