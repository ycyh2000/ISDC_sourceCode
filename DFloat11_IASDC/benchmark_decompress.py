"""Benchmark the fused IASDC CUDA decompression kernel."""

import argparse
from pathlib import Path
from statistics import mean, median, stdev

import cupy as cp
import numpy as np


THREADS = 32
CUDA_SOURCE = Path(__file__).with_name("decompress_cuda.cu")

KERNEL_INPUTS = (
    ("tree", np.int16),
    ("widths", np.uint8),
    ("mantissa", np.uint8),
    ("mantissa_offsets", np.int64),
    ("slots", np.uint8),
    ("signs", np.uint8),
    ("payload", np.uint8),
    ("payload_offsets", np.int64),
    ("bounds", np.uint32),
    ("masks", np.uint32),
    ("mask_offsets", np.int64),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--verify", type=Path, help="Reference uint16 BF16 bits in .npy")
    args = parser.parse_args()

    if args.warmup < 0 or args.iters < 1:
        parser.error("--warmup must be >= 0 and --iters must be >= 1")

    with cp.cuda.Device(args.device):
        with np.load(args.archive, allow_pickle=False) as archive:
            rows, cols = map(int, archive["shape"])
            base = int(archive["base_width"])
            layout = int(archive["layout"])

            if rows < 1 or cols < 8 or cols % 8 or layout not in (0, 1):
                raise ValueError("Invalid matrix shape or archive layout")

            inputs = []
            for name, dtype in KERNEL_INPUTS:
                if layout == 0 and name in ("bounds", "masks", "mask_offsets"):
                    inputs.append(cp.zeros(1, dtype=dtype))
                else:
                    inputs.append(
                        cp.asarray(np.ascontiguousarray(archive[name], dtype=dtype))
                    )

        kernel = cp.RawKernel(CUDA_SOURCE.read_text(encoding="utf-8"), "decode")
        output = cp.zeros((rows, cols), dtype=cp.uint16)
        errors = cp.zeros(rows, dtype=cp.int32)
        kernel_args = (
            *inputs,
            np.int32(cols // 8),
            np.int32(base),
            np.int32(layout),
            output,
            errors,
        )

        def launch():
            kernel((rows,), (THREADS,), kernel_args)

        # Run once to compile the kernel and check its output.
        launch()
        if np.any(errors.get()):
            raise RuntimeError("CUDA decompression reported an error")

        if args.verify is not None:
            expected = np.load(args.verify, allow_pickle=False)
            if expected.dtype != np.uint16:
                raise ValueError("Expected uint16 BF16 bit patterns in the reference")
            np.testing.assert_array_equal(output.get(), expected)
            print("PASS BF16 bit-exact verification", flush=True)

        for _ in range(args.warmup):
            launch()
        cp.cuda.get_current_stream().synchronize()

        start = cp.cuda.Event()
        stop = cp.cuda.Event()
        samples_ms = []

        for _ in range(args.iters):
            start.record()
            launch()
            stop.record()
            stop.synchronize()
            samples_ms.append(cp.cuda.get_elapsed_time(start, stop))

        if np.any(errors.get()):
            raise RuntimeError("CUDA decompression reported an error during timing")

        avg_ms = mean(samples_ms)
        std_ms = stdev(samples_ms) if len(samples_ms) > 1 else 0.0
        throughput = (output.nbytes / (1024**3)) / (avg_ms / 1000)
        layout_name = "compact" if layout == 1 else "padded"

        print(f"shape={rows}x{cols}, layout={layout_name}, device=cuda:{args.device}")
        print(f"warmup={args.warmup}, iters={args.iters}")
        print(f"mean_ms={avg_ms:.4f}, std_ms={std_ms:.4f}")
        print(f"median_ms={median(samples_ms):.4f}, min_ms={min(samples_ms):.4f}")
        print(f"dense_output_throughput={throughput:.3f} GiB/s")


if __name__ == "__main__":
    main()