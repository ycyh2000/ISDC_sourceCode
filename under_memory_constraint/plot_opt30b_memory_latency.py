import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BATCH_SIZES = (1, 2, 4, 8)
OFFLOAD_BLOCKS = range(10)
A6000_CAPACITY_GIB = 48.0

METHODS = {
    "cpu": ("CPU-Offload", "#5B9BD5", "o"),
    "iasdc": ("IASDC", "#E78AB0", "s"),
}

MARKER_STYLE = {
    "markersize": 5,
    "markeredgecolor": "black",
    "markeredgewidth": 0.7,
}

METRIC_PATTERNS = {
    "peak_mib": re.compile(r"^Peak memory:[ \t]*(\d+(?:\.\d+)?)[ \t]*MiB$"),
    "latency_mean_ms": re.compile(r"^Latency mean:[ \t]*(\d+(?:\.\d+)?)[ \t]*ms$"),
    "latency_std_ms": re.compile(r"^Latency std:[ \t]*(\d+(?:\.\d+)?)[ \t]*ms$"),
}


def read_results(summary):
    results = {}

    with summary.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["python_exit_code"] != "0" or row["tee_exit_code"] != "0":
                continue

            log = summary.parent / Path(row["log"]).name
            metrics = {}

            for line in log.read_text(encoding="utf-8").splitlines():
                for name, pattern in METRIC_PATTERNS.items():
                    match = pattern.fullmatch(line.strip())
                    if match:
                        metrics[name] = float(match.group(1))

            missing = METRIC_PATTERNS.keys() - metrics.keys()
            if missing:
                raise ValueError(f"Missing metrics in {log}: {', '.join(sorted(missing))}")

            key = (row["method"], int(row["batch_size"]), int(row["offload_blocks"]))
            results[key] = metrics

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path, help="Path to the sweep summary.tsv")
    args = parser.parse_args()

    summary = args.summary.resolve(strict=True)
    results = read_results(summary)
    if not results:
        raise ValueError(f"No successful benchmark results in {summary}")

    output_dir = summary.parent / "figures"
    output_dir.mkdir(exist_ok=True)

    memory_max = 1.05 * max(
        A6000_CAPACITY_GIB,
        max(metrics["peak_mib"] / 1024 for metrics in results.values()),
    )
    latency_max = 1.05 * max(
        metrics["latency_mean_ms"] + metrics["latency_std_ms"]
        for metrics in results.values()
    )

    for batch_size in BATCH_SIZES:
        fig, (ax_memory, ax_latency) = plt.subplots(
            1, 2, figsize=(10.5, 4.0), sharex=True, layout="constrained"
        )
        fig.suptitle(f"OPT-30B, batch size {batch_size}")

        for method, (label, color, marker) in METHODS.items():
            points = [
                results.get((method, batch_size, blocks), {})
                for blocks in OFFLOAD_BLOCKS
            ]
            peak_gib = [point.get("peak_mib", math.nan) / 1024 for point in points]
            latency_mean = [point.get("latency_mean_ms", math.nan) for point in points]
            latency_std = [point.get("latency_std_ms", math.nan) for point in points]

            ax_memory.plot(
                OFFLOAD_BLOCKS, peak_gib, label=label, color=color,
                marker=marker, linewidth=1.8, **MARKER_STYLE,
            )
            ax_latency.errorbar(
                OFFLOAD_BLOCKS, latency_mean, yerr=latency_std,
                label=label, color=color, marker=marker, linestyle="-",
                linewidth=1.8, elinewidth=1.1, capsize=3, **MARKER_STYLE,
            )

        ax_memory.axhline(
            A6000_CAPACITY_GIB, color="0.35", linestyle="--", linewidth=1.2,
            label="RTX A6000 capacity (48 GiB)",
        )

        ax_memory.set(
            title="Peak GPU memory",
            ylabel="Peak GPU memory (GiB)",
            ylim=(0, memory_max),
        )
        ax_latency.set(
            title="Latency (mean ± SD)",
            ylabel="Latency (ms)",
            ylim=(0, latency_max),
        )

        for ax in (ax_memory, ax_latency):
            ax.set(
                xlabel="Number of offloaded Transformer blocks",
                xticks=list(OFFLOAD_BLOCKS),
            )
            ax.grid(axis="y", alpha=0.2)

        ax_memory.legend(loc="lower left", frameon=False)
        ax_latency.legend(loc="best", frameon=False)

        stem = f"opt30b_memory_latency_bs{batch_size}"
        fig.savefig(output_dir / f"{stem}.pdf")
        fig.savefig(output_dir / f"{stem}.png", dpi=300)
        plt.close(fig)

    print(f"Figures saved in {output_dir}")


if __name__ == "__main__":
    main()