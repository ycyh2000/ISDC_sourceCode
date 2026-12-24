import argparse
import re
from pathlib import Path
from statistics import stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BATCH_SIZES = (1, 2, 4, 8)
SEQUENCE_LENGTH = 128
TIMED_ITERATIONS = 50

METHODS = {
    "cpu": ("CPU-Offload", "#B5C6E9", "o"),
    "iasdc": ("IASDC", "#F4B6BE", "s"),
}

NUMBER = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"

METRICS = {
    "peak_mib": ("Peak memory", "MiB"),
    "latency_mean": ("Latency mean", "ms"),
    "latency_std": ("Latency std", "ms"),
    "throughput_mean": ("Throughput mean", "tokens/s"),
    "throughput_std": ("Throughput std", "tokens/s"),
}

OPTIONAL_METRICS = {"latency_std", "throughput_std"}


def read_log(path, batch):
    log_text = path.read_text(encoding="utf-8-sig")
    values = {}

    for key, (label, unit) in METRICS.items():
        pattern = (
            rf"^[ \t]*{re.escape(label)}:[ \t]*"
            rf"{NUMBER}[ \t]*{re.escape(unit)}[ \t]*$"
        )
        matches = re.findall(pattern, log_text, flags=re.MULTILINE)

        if matches:
            values[key] = float(matches[-1])
        elif key not in OPTIONAL_METRICS:
            raise ValueError(f"{path}: missing '{label}'")

    if "throughput_std" not in values:
        pattern = (
            rf"^[ \t]*Measured[ \t]+(\d+)/{TIMED_ITERATIONS}:"
            rf"[ \t]*{NUMBER}[ \t]*ms[ \t]*$"
        )
        measured = re.findall(pattern, log_text, flags=re.MULTILINE)

        expected_indices = list(range(1, TIMED_ITERATIONS + 1))
        if [int(index) for index, _ in measured] != expected_indices:
            raise ValueError(
                f"{path}: missing 'Throughput std' and a complete set of "
                f"{TIMED_ITERATIONS} measured latencies"
            )

        latencies_ms = [float(milliseconds) for _, milliseconds in measured]
        if any(milliseconds <= 0 for milliseconds in latencies_ms):
            raise ValueError(f"{path}: measured latencies must be positive")

        tokens_per_iteration = batch * SEQUENCE_LENGTH
        rates = [
            tokens_per_iteration * 1000 / milliseconds
            for milliseconds in latencies_ms
        ]
        values["throughput_std"] = stdev(rates)

    return values


def plot_series(ax, values, color, marker, label, errors=None):
    ax.plot(
        BATCH_SIZES,
        values,
        color=color,
        marker=marker,
        linewidth=2.4,
        markersize=6,
        markeredgecolor="0.35",
        markeredgewidth=0.6,
        label=label,
    )

    if errors is None:
        return

    measured = [
        (batch, value, error)
        for batch, value, error in zip(BATCH_SIZES, values, errors)
        if error is not None
    ]
    if measured:
        batches, means, stds = zip(*measured)
        ax.errorbar(
            batches,
            means,
            yerr=stds,
            fmt="none",
            ecolor=color,
            elinewidth=1.4,
            capsize=3,
            capthick=1.1,
            zorder=4,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Plot OPT-30B full-offload memory, latency, and throughput."
    )
    parser.add_argument("--cpu-dir", type=Path, required=True)
    parser.add_argument("--iasdc-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    log_dirs = {"cpu": args.cpu_dir, "iasdc": args.iasdc_dir}
    results = {}

    for method, directory in log_dirs.items():
        results[method] = [
            read_log(
                directory / (
                    f"opt30b_{method}_ram_bs{batch}_seq{SEQUENCE_LENGTH}"
                    f"_10w_{TIMED_ITERATIONS}i.log"
                ),
                batch,
            )
            for batch in BATCH_SIZES
        ]

    fig, (ax_memory, ax_latency, ax_throughput) = plt.subplots(
        1, 3, figsize=(12.0, 3.6), sharex=True
    )
    fig.subplots_adjust(
        left=0.08, right=0.98, bottom=0.18, top=0.77, wspace=0.36
    )

    for method, (label, color, marker) in METHODS.items():
        metrics = results[method]

        plot_series(
            ax_memory,
            [run["peak_mib"] / 1024 for run in metrics],
            color, marker, label,
        )
        plot_series(
            ax_latency,
            [run["latency_mean"] for run in metrics],
            color, marker, label,
            errors=[run.get("latency_std") for run in metrics],
        )
        plot_series(
            ax_throughput,
            [run["throughput_mean"] for run in metrics],
            color, marker, label,
            errors=[run["throughput_std"] for run in metrics],
        )

    ax_memory.set(title="Peak GPU memory", ylabel="Memory (GiB)")
    ax_latency.set(title="Latency (mean ± SD)", ylabel="Latency (ms)")
    ax_throughput.set(
        title="Throughput (mean ± SD)", ylabel="Throughput (tokens/s)"
    )

    for ax in (ax_memory, ax_latency, ax_throughput):
        ax.set(xlabel="Batch size", ylim=(min(0, ax.get_ylim()[0]), None))
        ax.set_xticks(BATCH_SIZES)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.88", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = ax_memory.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "opt30b_full_offload_vs_batch_size"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {stem}.pdf and {stem}.png")


if __name__ == "__main__":
    main()