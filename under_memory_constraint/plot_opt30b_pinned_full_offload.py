"""Plot OPT-30B full-offload results with pinned host memory."""

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BATCH_SIZES = (1, 2, 4, 8)
OFFLOADED_BLOCKS = 48

METHODS = {
    "cpu": ("CPU-Offload", "#B5C6E9", "o"),
    "iasdc": ("IASDC", "#F4B6BE", "s"),
}

PANELS = (
    ("memory", "Peak GPU memory", "Memory (GiB)"),
    ("latency", "Latency (mean ± SD)", "Latency (ms)"),
    ("throughput", "Throughput (mean ± SD)", "Throughput (tokens/s)"),
)

LOG_METRICS = {
    "memory": ("Peak memory", "MiB"),
    "latency": ("Latency mean", "ms"),
    "latency_std": ("Latency std", "ms"),
    "throughput": ("Throughput mean", "tokens/s"),
    "throughput_std": ("Throughput std", "tokens/s"),
}

NUMBER = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"


def read_log(log):
    content = log.read_text(encoding="utf-8-sig")
    values = {}

    for key, (label, unit) in LOG_METRICS.items():
        pattern = (
            rf"^[ \t]*{re.escape(label)}:[ \t]*"
            rf"{NUMBER}[ \t]*{re.escape(unit)}[ \t]*$"
        )
        matches = re.findall(pattern, content, flags=re.MULTILINE)
        if not matches:
            raise ValueError(f"{log}: missing '{label}'")

        values[key] = float(matches[-1])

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

            if method in METHODS and batch in BATCH_SIZES and blocks == OFFLOADED_BLOCKS:
                log = summary.parent / Path(row["log"]).name
                results[method, batch] = read_log(log)

    if not results:
        raise ValueError(f"{summary}: no successful full-offload runs")

    return results


def plot_series(ax, results, metric, method):
    label, color, marker = METHODS[method]
    points = [results.get((method, batch), {}) for batch in BATCH_SIZES]
    means = [point.get(metric, math.nan) for point in points]

    ax.plot(
        BATCH_SIZES,
        means,
        label=label,
        color=color,
        marker=marker,
        linewidth=2.0,
        markersize=5,
        markeredgecolor="black",
        markeredgewidth=0.7,
        zorder=3,
    )

    if metric == "memory":
        return

    std_key = f"{metric}_std"
    error_points = [
        (batch, point[metric], point[std_key])
        for batch, point in zip(BATCH_SIZES, points)
        if std_key in point
    ]
    if error_points:
        batches, centers, stds = zip(*error_points)
        ax.errorbar(
            batches,
            centers,
            yerr=stds,
            fmt="none",
            ecolor=color,
            elinewidth=1.4,
            capsize=3,
            capthick=1.1,
            zorder=4,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Path to the full-offload summary.tsv")
    args = parser.parse_args()

    summary = args.summary.resolve(strict=True)
    results = read_results(summary)

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.77, wspace=0.38)

    for ax, (metric, title, ylabel) in zip(axes, PANELS):
        for method in METHODS:
            plot_series(ax, results, metric, method)

        ax.set(
            title=title,
            xlabel="Batch size",
            ylabel=ylabel,
            xlim=(0.65, 8.35),
        )
        ax.set_xticks(BATCH_SIZES)
        ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.88", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
    )

    output_dir = summary.parent / "figures"
    output_dir.mkdir(exist_ok=True)
    stem = output_dir / "opt30b_pinned_full_offload_vs_batch_size"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {stem}.pdf and {stem}.png")


if __name__ == "__main__":
    main()


#
# python plot_opt30b_pinned_full_offload.py \
#   --baseline-summary ./pinned_offloadall_log/opt30b_20261206_090747_ujLoGQ/summary.tsv \
#   --pipeline-summary /data/ycyh/ISDC_new/under_memory_constraint/pipeline/pinned_pipeline_offloadall_logs/opt30b_20261206_151857_5FZLT8/summary.tsv \
#   --output-dir ./figures
