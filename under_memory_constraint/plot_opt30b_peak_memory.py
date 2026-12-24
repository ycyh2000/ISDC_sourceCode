import argparse
import csv
import math
import re
from pathlib import Path
from statistics import stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BATCH_SIZES = (1, 2, 4, 8)
OFFLOAD_BLOCKS = tuple(range(10))
A6000_CAPACITY_GIB = 48.0
SEQUENCE_LENGTH = 128
TIMED_ITERATIONS = 50

METHODS = {
    "cpu": ("CPU-Offload", "#B5C6E9", "o"),
    "iasdc": ("IASDC", "#F4B6BE", "s"),
}

PANELS = (
    ("memory", "Peak GPU memory", "Memory (GiB)"),
    ("latency", "Latency (mean ± SD)", "Latency (ms)"),
    ("throughput", "Throughput (mean ± SD)", "Throughput (tokens/s)"),
)

METRICS = {
    "memory": ("Peak memory", "MiB"),
    "latency": ("Latency mean", "ms"),
    "latency_std": ("Latency std", "ms"),
    "throughput": ("Throughput mean", "tokens/s"),
    "throughput_std": ("Throughput std", "tokens/s"),
}

NUMBER = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
MEASURED_LATENCY = re.compile(
    rf"^[ \t]*Measured[ \t]+(\d+)/{TIMED_ITERATIONS}:[ \t]*{NUMBER}[ \t]*ms[ \t]*$",
    re.MULTILINE,
)


def read_log(log, batch_size):
    log_text = log.read_text(encoding="utf-8-sig")
    metrics = {}

    for key, (label, unit) in METRICS.items():
        pattern = (
            rf"^[ \t]*{re.escape(label)}:[ \t]*"
            rf"{NUMBER}[ \t]*{re.escape(unit)}[ \t]*$"
        )
        matches = re.findall(pattern, log_text, flags=re.MULTILINE)
        if matches:
            metrics[key] = float(matches[-1])
        elif key != "throughput_std":
            raise ValueError(f"{log}: missing '{label}'")

    if "throughput_std" not in metrics:
        measured = MEASURED_LATENCY.findall(log_text)
        expected = list(range(1, TIMED_ITERATIONS + 1))
        if [int(index) for index, _ in measured] != expected:
            raise ValueError(
                f"{log}: missing 'Throughput std' and a complete set of "
                f"{TIMED_ITERATIONS} measured latencies"
            )

        latencies_ms = [float(duration) for _, duration in measured]
        if any(duration <= 0 for duration in latencies_ms):
            raise ValueError(f"{log}: measured latencies must be positive")

        tokens_per_iteration = batch_size * SEQUENCE_LENGTH
        metrics["throughput_std"] = stdev(
            tokens_per_iteration * 1000 / duration for duration in latencies_ms
        )

    metrics["memory"] /= 1024
    return metrics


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
                results[method, batch, blocks] = read_log(log, batch)

    if not results:
        raise ValueError(f"No successful benchmark results in {summary}")

    return results


def plot_series(ax, points, metric, label, color, marker):
    means = [point.get(metric, math.nan) for point in points]
    ax.plot(
        OFFLOAD_BLOCKS,
        means,
        label=label,
        color=color,
        marker=marker,
        linewidth=1.8,
        markersize=5,
        markeredgecolor="black",
        markeredgewidth=0.7,
        zorder=3,
    )

    std_key = f"{metric}_std"
    error_points = [
        (blocks, point[metric], point[std_key])
        for blocks, point in zip(OFFLOAD_BLOCKS, points)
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
            elinewidth=1.2,
            capsize=3,
            capthick=1.0,
            zorder=4,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Plot OPT-30B peak memory, latency, and throughput."
    )
    parser.add_argument("summary", type=Path, help="Path to the sweep summary.tsv")
    args = parser.parse_args()

    summary = args.summary.resolve(strict=True)
    results = read_results(summary)

    fig, axes = plt.subplots(
        nrows=len(BATCH_SIZES),
        ncols=len(PANELS),
        figsize=(15, 11),
        sharex=True,
        sharey="col",
    )
    fig.subplots_adjust(top=0.92, bottom=0.07, hspace=0.27, wspace=0.32)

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
            ax.grid(axis="y", alpha=0.2)

            if row == 0:
                ax.set_title(title)
            if row == len(BATCH_SIZES) - 1:
                ax.set_xlabel("Number of offloaded Transformer blocks")

    for col, (metric, _, _) in enumerate(PANELS):
        std_key = f"{metric}_std"
        lower = min(point[metric] - point.get(std_key, 0.0) for point in results.values())
        upper = max(point[metric] + point.get(std_key, 0.0) for point in results.values())

        if metric == "memory":
            upper = max(upper, A6000_CAPACITY_GIB)

        axes[0, col].set_ylim(min(0.0, lower), 1.05 * max(upper, 1.0))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
        frameon=False,
    )

    output_dir = summary.parent / "figures"
    output_dir.mkdir(exist_ok=True)
    stem = output_dir / "opt30b_memory_latency_throughput_all_batches"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {stem}.pdf and {stem}.png")


if __name__ == "__main__":
    main()