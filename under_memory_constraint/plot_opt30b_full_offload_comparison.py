"""Plot OPT-30B full-offload results for three pinned-memory configurations."""

import argparse
import csv
import math
import re
from pathlib import Path
from statistics import stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BATCHES = (1, 2, 4, 8)
BLOCKS = 48
SEQ_LEN = 128
ITERATIONS = 50
METHODS = {
    "cpu": ("CPU-Offload", "#B5C6E9", "o", "-"),
    "serial": ("IASDC (serial H2D)", "#F4B6BE", "s", "-"),
    "pipeline": ("IASDC (H2D pipeline)", "#B44D78", "^", "--"),
}
PANELS = (
    ("memory", "Peak GPU memory", "Memory (GiB)"),
    ("latency", "Latency", "Latency (ms)"),
    ("throughput", "Throughput", "Throughput (tokens/s)"),
)
METRICS = {
    "memory": ("Peak memory", "MiB"),
    "latency": ("Latency mean", "ms"),
    "latency_std": ("Latency std", "ms"),
    "throughput": ("Throughput mean", "tokens/s"),
    "throughput_std": ("Throughput std", "tokens/s"),
}
NUMBER = r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
MEASURED = re.compile(
    rf"^[ \t]*Measured[ \t]+(\d+)/{ITERATIONS}:[ \t]*{NUMBER}[ \t]*ms[ \t]*$",
    re.MULTILINE,
)


def read_log(path, batch):
    content = path.read_text(encoding="utf-8-sig")
    values = {}
    for key, (label, unit) in METRICS.items():
        pattern = rf"^[ \t]*{re.escape(label)}:[ \t]*{NUMBER}[ \t]*{re.escape(unit)}[ \t]*$"
        matches = re.findall(pattern, content, re.MULTILINE)
        if matches:
            values[key] = float(matches[-1])
        elif not key.endswith("_std"):
            raise ValueError(f"{path}: missing {label}")

    if "latency_std" not in values or "throughput_std" not in values:
        measurements = MEASURED.findall(content)
        if [int(index) for index, _ in measurements] != list(range(1, ITERATIONS + 1)):
            raise ValueError(f"{path}: missing std and a complete set of {ITERATIONS} timings")
        elapsed = [float(value) for _, value in measurements]
        if any(value <= 0 for value in elapsed):
            raise ValueError(f"{path}: all measured latencies must be positive")
        if "latency_std" not in values:
            values["latency_std"] = stdev(elapsed)
        if "throughput_std" not in values:
            values["throughput_std"] = stdev(batch * SEQ_LEN * 1000 / ms for ms in elapsed)

    values["memory"] /= 1024
    return values


def read_summary(path, method_map):
    results = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            method = method_map.get(row["method"])
            batch = int(row["batch_size"])
            if method is None or batch not in BATCHES or int(row["offload_blocks"]) != BLOCKS:
                continue
            if row["python_exit_code"] != "0" or row["tee_exit_code"] != "0":
                continue
            key = (method, batch)
            if key in results:
                raise ValueError(f"{path}: duplicate result for {method}, batch {batch}")
            results[key] = read_log(path.parent / Path(row["log"]).name, batch)
    return results


def plot(results, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.77, wspace=0.38)
    for ax, (metric, title, ylabel) in zip(axes, PANELS):
        for method, (label, color, marker, linestyle) in METHODS.items():
            points = [results.get((method, batch), {}) for batch in BATCHES]
            means = [point.get(metric, math.nan) for point in points]
            ax.plot(
                BATCHES, means, label=label, color=color, linestyle=linestyle,
                marker=marker, markeredgecolor="black", markeredgewidth=0.7,
                linewidth=1.8, markersize=5, zorder=3,
            )
            if metric != "memory":
                errors = [
                    (batch, point[metric], point[f"{metric}_std"])
                    for batch, point in zip(BATCHES, points)
                    if point
                ]
                if errors:
                    batches, centers, stds = zip(*errors)
                    ax.errorbar(
                        batches, centers, yerr=stds, fmt="none", ecolor=color,
                        elinewidth=1.4, capsize=3, capthick=1.1, zorder=4,
                    )

        ax.set(title=title, xlabel="Batch size", ylabel=ylabel, xlim=(0.65, 8.35))
        ax.set_xticks(BATCHES)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.88", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "opt30b_pinned_full_offload_pipeline_comparison"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--pipeline-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    results = read_summary(args.baseline_summary, {"cpu": "cpu", "iasdc": "serial"})
    results.update(read_summary(args.pipeline_summary, {"iasdc": "pipeline"}))
    if not results:
        parser.error("No successful 48-block offload runs found")
    for method, (label, _, _, _) in METHODS.items():
        missing = [batch for batch in BATCHES if (method, batch) not in results]
        if missing:
            print(f"{label}: missing successful results for batch sizes {missing}")
    plot(results, args.output_dir)


if __name__ == "__main__":
    main()


# cd /data/ycyh/ISDC_new/under_memory_constraint
#
# python plot_opt30b_full_offload_comparison.py \
#   --baseline-summary ./pinned_offloadall_log/opt30b_20261206_090747_ujLoGQ/summary.tsv \
#   --pipeline-summary ./pipeline/pinned_pipeline_offloadall_logs/opt30b_20261206_151857_5FZLT8/summary.tsv \
#   --output-dir ./figures