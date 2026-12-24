"""Compress BF16 sparse weights with IASDC mantissa coding."""
import json
from pathlib import Path

import numpy as np

THREADS = 32


def load_weights(path):
    path = Path(path)
    if path.suffix == ".json":
        with path.open(encoding="utf-8-sig") as source:
            values = np.asarray(json.load(source), dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("JSON weights must be finite float32 values")
        bits = values.view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return np.load(path, allow_pickle=False)


def retained_weights(raw, allow_prune=False):
    if raw.dtype != np.uint16 or raw.ndim != 2 or not raw.size or raw.shape[1] % 8:
        raise ValueError("Expected a nonempty 2-D uint16 BF16 matrix with columns divisible by 8")
    groups = raw.reshape(-1, 8)
    if not allow_prune and np.any(np.count_nonzero(groups, axis=1) > 4):
        raise ValueError("Input is not 4:8 sparse. Pass --allow-prune to select the top four.")
    magnitude = (groups & 0x7fff).astype(np.int32)
    keys = np.where(magnitude > 0x7f80, 1, -magnitude)
    if not allow_prune:
        # Keep every stored bit pattern, including negative zero and NaNs.
        keys[groups == 0] = 2
    slots = np.sort(np.argsort(keys, axis=1, kind="stable")[:, :4], axis=1)
    values = np.take_along_axis(groups, slots, axis=1)
    order = np.argsort(values & 127, axis=1, kind="stable")
    values = np.take_along_axis(values, order, axis=1)
    slots = np.take_along_axis(slots, order, axis=1).astype(np.uint8)
    return values, slots



FIELDS = ("widths", "mantissa", "row_bits", "slots", "signs", "exponents")
FORMAT = "iasdc-only-v1"


def pack_into(out, offsets, widths, values):
    offsets, widths, values = np.broadcast_arrays(offsets, widths, values)
    active = widths > 0
    offsets, widths, values = offsets[active], widths[active], values[active]
    byte, bit = offsets // 8, offsets % 8
    window = values.astype(np.int64) << (16 - bit - widths)
    np.bitwise_or.at(out, byte, (window >> 8).astype(np.uint8))
    crossing = bit + widths > 8
    np.bitwise_or.at(out, byte[crossing] + 1, window[crossing].astype(np.uint8))


def compress(raw, allow_prune=False, chunk_rows=128):
    if raw.dtype != np.uint16 or raw.ndim != 2 or not raw.size or raw.shape[1] % 8:
        raise ValueError("Expected a nonempty uint16 BF16 matrix with columns divisible by eight")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    rows, cols = raw.shape
    groups = cols // 8
    required = np.empty((rows, groups), dtype=np.uint8)
    for first in range(0, rows, chunk_rows):
        part = raw[first:first + chunk_rows]
        values, _ = retained_weights(part, allow_prune)
        delta = np.diff(values & 127, axis=1)
        required[first:first + len(part)] = np.searchsorted(
            [0, 1, 3, 7, 15, 31, 63, 127], delta.max(axis=1)
        ).reshape(-1, groups)

    histogram = np.bincount(required.ravel(), minlength=8)
    base = min(range(8), key=lambda b: sum(
        int(count) * ((7 - b).bit_length() + 3 * max(b, w))
        for w, count in enumerate(histogram)
    ))
    width_bits = (7 - base).bit_length()
    actual = np.maximum(required, base)
    row_bits = np.r_[0, np.cumsum(7 * groups + 3 * actual.sum(axis=1, dtype=np.int64))]
    widths = np.zeros((rows * groups * width_bits + 7) // 8, np.uint8)
    mantissa = np.zeros((int(row_bits[-1]) + 7) // 8, np.uint8)
    slots = np.empty((rows, groups, 4), np.uint8)
    exponents = np.empty_like(slots)
    signs = np.empty((rows * groups + 1) // 2, np.uint8)

    # Each chunk starts at a whole sign byte, except for a possible final partial byte.
    chunk_rows += chunk_rows % 2
    for first in range(0, rows, chunk_rows):
        part = raw[first:first + chunk_rows]
        end = first + len(part)
        values, positions = retained_weights(part, allow_prune)
        w = actual[first:end].reshape(-1).astype(np.int64)
        idx = np.arange(first * groups, end * groups, dtype=np.int64)
        pack_into(widths, idx * width_bits, width_bits, w - base)
        length = 7 + 3 * w
        starts = row_bits[first] + np.cumsum(length) - length
        low = values & 127
        pack_into(mantissa, starts, 7, low[:, 0])
        deltas = np.diff(low, axis=1)
        for i in range(3):
            pack_into(mantissa, starts + 7 + i * w, w, deltas[:, i])
        slots[first:end] = positions.reshape(-1, groups, 4)
        exponents[first:end] = ((values >> 7) & 255).reshape(-1, groups, 4)
        signs[first * groups // 2:(end * groups + 1) // 2] = np.packbits(
            (values >> 15).ravel().astype(np.uint8), bitorder="big"
        )

    return dict(format=np.asarray(FORMAT), shape=np.asarray(raw.shape, np.int64),
                base=np.int64(base), widths=widths, mantissa=mantissa, row_bits=row_bits,
                slots=slots.ravel(), signs=signs, exponents=exponents.ravel())


def safe_weights(model_dir):
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        files = sorted({model_dir / name for name in mapping.values()})
    else:
        files = [model_dir / "model.safetensors"]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def main():
    import argparse
    import re

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--matrix", type=Path)
    source.add_argument("--json-dir", type=Path)
    source.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-prune", action="store_true", help="Keep four largest magnitudes per group.")
    parser.add_argument("--select", default=r"^model\.layers\.\d+\.(self_attn|mlp)\..+\.weight$")
    args = parser.parse_args()

    def save(raw, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as out:
            np.savez(out, **compress(raw, args.allow_prune))
        print(f"Saved {path} {raw.shape}", flush=True)

    if args.matrix:
        save(load_weights(args.matrix), args.output)
    elif args.json_dir:
        paths = sorted(args.json_dir.glob("*.json"))
        if not paths:
            parser.error("No JSON matrices found")
        for path in paths:
            save(load_weights(path), args.output / (path.stem + ".npz"))
    else:
        import torch
        from safetensors import safe_open

        count = 0
        for path in safe_weights(args.model):
            with safe_open(path, framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    if re.search(args.select, name):
                        weight = shard.get_tensor(name).to(torch.bfloat16).contiguous()
                        raw = weight.view(torch.int16).numpy().view(np.uint16)
                        save(raw, args.output / (name.removesuffix(".weight") + ".npz"))
                        del raw, weight
                        count += 1
        if not count:
            parser.error("--select matched no weights")


if __name__ == "__main__":
    main()
