"""Compare OPT-30B pinned-memory offload with and without H2D pipelining."""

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
SEQUENCE_LENGTH = 128
TIMED_ITERATIONS = 50
A6000_CAPACITY_GIB = 48.0

METHODS = {
    "cpu": ("CPU-Offload", "#B5C6E9", "o", "-"),
    "iasdc": ("IASDC (serial H2D)", "#F4B6BE", "s", "-"),
    "pipeline": ("IASDC (H2D pipeline)", "#B44D78", "^", "--"),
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
STD_METRICS = ("latency_std", "throughput_std")

NUMBER = r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
MEASURED_LATENCY = re.compile(
    rf"^[ \t]*Measured[ \t]+(\d+)/{TIMED_ITERATIONS}:[ \t]*"
    rf"{NUMBER}[ \t]*ms[ \t]*$",
    re.MULTILINE,
)


def read_log(path, batch_size):
    content = path.read_text(encoding="utf-8-sig")
    metrics = {}

    for key, (label, unit) in LOG_METRICS.items():
        pattern = (
            rf"^[ \t]*{re.escape(label)}:[ \t]*"
            rf"{NUMBER}[ \t]*{re.escape(unit)}[ \t]*$"
        )
        matches = re.findall(pattern, content, flags=re.MULTILINE)
        if matches:
            metrics[key] = float(matches[-1])
        elif key not in STD_METRICS:
            raise ValueError(f"{path}: missing '{label}'")

    # Reconstruct missing SDs from the measured iterations when needed.
    if any(key not in metrics for key in STD_METRICS):
        measured = MEASURED_LATENCY.findall(content)
        expected = list(range(1, TIMED_ITERATIONS + 1))
        if [int(index) for index, _ in measured] != expected:
            raise ValueError(
                f"{path}: missing a standard deviation and a complete set "
                f"of {TIMED_ITERATIONS} measured latencies"
            )

        latencies_ms = [float(duration) for _, duration in measured]
        if any(duration <= 0 for duration in latencies_ms):
            raise ValueError(f"{path}: measured latencies must be positive")

        if "latency_std" not in metrics:
            metrics["latency_std"] = stdev(latencies_ms)
        if "throughput_std" not in metrics:
            tokens = batch_size * SEQUENCE_LENGTH
            metrics["throughput_std"] = stdev(
                tokens * 1000 / duration for duration in latencies_ms
            )

    metrics["memory"] /= 1024
    return metrics


def read_summary(summary, method_map):
    results = {}
    with summary.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["python_exit_code"] != "0" or row["tee_exit_code"] != "0":
                continue

            method = method_map.get(row["method"])
            batch = int(row["batch_size"])
            blocks = int(row["offload_blocks"])
            if method is None or batch not in BATCH_SIZES or blocks not in OFFLOAD_BLOCKS:
                continue

            # The sweep saves each log next to its summary.
            log = summary.parent / Path(row["log"]).name
            results[method, batch, blocks] = read_log(log, batch)

    if not results:
        raise ValueError(f"{summary}: no matching successful benchmark runs")

    return results


def plot_series(ax, results, method, batch, metric):
    label, color, marker, linestyle = METHODS[method]
    points = [
        results.get((method, batch, blocks), {})
        for blocks in OFFLOAD_BLOCKS
    ]
    means = [point.get(metric, math.nan) for point in points]

    ax.plot(
        OFFLOAD_BLOCKS,
        means,
        label=label,
        color=color,
        marker=marker,
        linestyle=linestyle,
        linewidth=1.8,
        markersize=5,
        markeredgecolor="black",
        markeredgewidth=0.7,
        zorder=3,
    )

    if metric == "memory":
        return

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--pipeline-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    results = read_summary(
        args.baseline_summary, {"cpu": "cpu", "iasdc": "iasdc"}
    )
    # Both runners write "iasdc" in summary.tsv. Use the input source
    # to distinguish the pipeline results from the serial results.
    results.update(read_summary(args.pipeline_summary, {"iasdc": "pipeline"}))

    fig, axes = plt.subplots(
        len(BATCH_SIZES), len(PANELS),
        figsize=(15, 11), sharex=True, sharey="col",
    )
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.08, top=0.92,
        hspace=0.27, wspace=0.33,
    )

    for row, batch in enumerate(BATCH_SIZES):
        for column, (metric, title, ylabel) in enumerate(PANELS):
            ax = axes[row, column]
            for method in METHODS:
                plot_series(ax, results, method, batch, metric)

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
            ax.set_axisbelow(True)

            if row == 0:
                ax.set_title(title)
            if row == len(BATCH_SIZES) - 1:
                ax.set_xlabel("Number of offloaded Transformer blocks")

    for column, (metric, _, _) in enumerate(PANELS):
        std_key = f"{metric}_std"
        lower = min(point[metric] - point.get(std_key, 0.0) for point in results.values())
        upper = max(point[metric] + point.get(std_key, 0.0) for point in results.values())
        if metric == "memory":
            upper = max(upper, A6000_CAPACITY_GIB)
        axes[0, column].set_ylim(min(0.0, lower), 1.05 * max(upper, 1.0))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center",
        bbox_to_anchor=(0.5, 0.985), ncol=4, frameon=False,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "opt30b_pinned_pipeline_comparison"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


if __name__ == "__main__":
    main()



# cd /data/ycyh/ISDC_new/under_memory_constraint
#
# python plot_opt30b_pipeline_comparsion.py \
#   --baseline-summary ./pinned_logs/opt30b_20261206_072758_*/summary.tsv \
#   --pipeline-summary ./pipeline/pinned_pipeline_logs/opt30b_20261206_132210_*/summary.tsv \
#   --output-dir ./figures