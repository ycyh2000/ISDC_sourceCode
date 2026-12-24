import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BATCH_SIZES = (1, 2, 4, 8)
OFFLOAD_BLOCKS = tuple(range(10))
A6000_CAPACITY_GIB = 48.0

METHODS = {
    "cpu": ("CPU-Offload", "#B5C6E9", "o"),
    "iasdc": ("IASDC", "#F4B6BE", "s"),
}

METRICS = {
    "memory": ("Peak memory", "MiB"),
    "latency": ("Latency mean", "ms"),
    "latency_std": ("Latency std", "ms"),
    "throughput": ("Throughput mean", "tokens/s"),
    "throughput_std": ("Throughput std", "tokens/s"),
}

PANELS = (
    ("memory", "Peak GPU memory", "Memory (GiB)"),
    ("latency", "Latency (mean ± SD)", "Latency (ms)"),
    ("throughput", "Throughput (mean ± SD)", "Throughput (tokens/s)"),
)

NUMBER = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"


def read_log(log):
    content = log.read_text(encoding="utf-8-sig")
    values = {}

    for key, (label, unit) in METRICS.items():
        pattern = (
            rf"^[ \t]*{re.escape(label)}:[ \t]*"
            rf"{NUMBER}[ \t]*{re.escape(unit)}[ \t]*$"
        )
        matches = re.findall(pattern, content, flags=re.MULTILINE)
        if matches:
            values[key] = float(matches[-1])
        elif not key.endswith("_std"):
            raise ValueError(f"{log}: missing '{label}'")

    values["memory"] /= 1024
    return values


def read_results(summary):
    results = {}

    with summary.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["python_exit_code"] != "0" or row["tee_exit_code"] != "0":
                continue

            method = row["method"]
            batch = int(row["batch_size"])
            blocks = int(row["offload_blocks"])

            if method in METHODS and batch in BATCH_SIZES and blocks in OFFLOAD_BLOCKS:
                log = summary.parent / Path(row["log"]).name
                results[method, batch, blocks] = read_log(log)

    if not results:
        raise ValueError(f"No successful benchmark runs found in {summary}")

    return results


def plot_series(ax, points, metric, label, color, marker):
    means = [point.get(metric, math.nan) for point in points]
    ax.plot(
        OFFLOAD_BLOCKS,
        means,
        label=label,
        color=color,
        marker=marker,
        linewidth=2.0,
        markersize=5,
        markeredgecolor="0.4",
        markeredgewidth=0.5,
        zorder=3,
    )

    if metric == "memory":
        return

    std_key = f"{metric}_std"
    error_points = [
        (block, point[metric], point[std_key])
        for block, point in zip(OFFLOAD_BLOCKS, points)
        if std_key in point
    ]

    if error_points:
        blocks, centers, stds = zip(*error_points)
        ax.errorbar(
            blocks,
            centers,
            yerr=stds,
            fmt="none",
            ecolor=color,
            elinewidth=1.4,
            capsize=0,
            zorder=4,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Plot OPT-30B pinned-memory offload benchmark results."
    )
    parser.add_argument("summary", type=Path, help="Path to the pinned sweep summary.tsv")
    args = parser.parse_args()

    summary = args.summary.resolve(strict=True)
    results = read_results(summary)

    fig, axes = plt.subplots(
        nrows=len(BATCH_SIZES),
        ncols=len(PANELS),
        figsize=(14.5, 10.5),
        sharex=True,
        sharey="col",
    )
    fig.subplots_adjust(
        left=0.10, right=0.98, bottom=0.08, top=0.88,
        hspace=0.25, wspace=0.35,
    )
    fig.suptitle("OPT-30B with pinned host memory", y=0.98)

    for row, batch in enumerate(BATCH_SIZES):
        for col, (metric, title, ylabel) in enumerate(PANELS):
            ax = axes[row, col]

            for method, (label, color, marker) in METHODS.items():
                points = [
                    results.get((method, batch, blocks), {})
                    for blocks in OFFLOAD_BLOCKS
                ]
                plot_series(ax, points, metric, label, color, marker)

            if metric == "memory":
                ax.axhline(
                    A6000_CAPACITY_GIB,
                    color="0.35",
                    linestyle="--",
                    linewidth=1.2,
                    label="RTX A6000 capacity (48 GiB)",
                )
                ylabel = f"Batch size {batch}\n{ylabel}"

            ax.set_ylabel(ylabel)
            ax.set_xticks(OFFLOAD_BLOCKS)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="0.88", linewidth=0.8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if row == 0:
                ax.set_title(title)
            if row == len(BATCH_SIZES) - 1:
                ax.set_xlabel("Number of offloaded Transformer blocks")

    for col, (metric, _, _) in enumerate(PANELS):
        std_key = f"{metric}_std"
        lower = min(
            point[metric] - point.get(std_key, 0.0)
            for point in results.values()
        )
        upper = max(
            point[metric] + point.get(std_key, 0.0)
            for point in results.values()
        )

        if metric == "memory":
            upper = max(upper, A6000_CAPACITY_GIB)

        axes[0, col].set_ylim(min(0.0, lower), 1.05 * max(upper, 1.0))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.943),
        ncol=3,
        frameon=False,
    )

    output_dir = summary.parent / "figures"
    output_dir.mkdir(exist_ok=True)
    stem = output_dir / "opt30b_pinned_memory_latency_throughput_all_batches"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {stem}.pdf and {stem}.png")


if __name__ == "__main__":
    main()