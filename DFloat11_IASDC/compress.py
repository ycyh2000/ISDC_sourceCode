"""Encode 4:8 BF16 weights with thread-local exponent streams."""
import heapq
import json
from pathlib import Path

import numpy as np

THREADS = 32
VERSION = 1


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


def build_codebook(symbols):
    counts = np.bincount(symbols.ravel(), minlength=256)
    heap = [(int(n), i, i) for i, n in enumerate(counts) if n]
    heapq.heapify(heap)
    nodes = []
    while len(heap) > 1:
        n1, _, left = heapq.heappop(heap)
        n2, _, right = heapq.heappop(heap)
        heapq.heappush(heap, (n1 + n2, 256 + len(nodes), (left, right)))
        nodes.append(None)

    tree = []
    codes = {}

    def insert(node, value, width):
        index = len(tree)
        tree.append([-1, -1, -1])
        if isinstance(node, int):
            tree[index][2] = node
            codes[node] = (value, width)
        else:
            tree[index][0] = insert(node[0], value << 1, width + 1)
            tree[index][1] = insert(node[1], (value << 1) | 1, width + 1)
        return index

    root = heap[0][2]
    if isinstance(root, int):
        tree.append([1, -1, -1])
        insert(root, 0, 1)
    else:
        insert(root, 0, 0)
    return codes, np.asarray(tree, dtype=np.int16)


class BitWriter:
    def __init__(self):
        self.data = bytearray()
        self.buffer = self.pending = self.size = 0

    def write(self, value, width):
        self.buffer = (self.buffer << width) | int(value)
        self.pending += width
        self.size += width
        while self.pending >= 8:
            self.pending -= 8
            self.data.append(self.buffer >> self.pending)
            self.buffer &= (1 << self.pending) - 1

    def finish(self):
        if self.pending:
            return bytes(self.data) + bytes([self.buffer << (8 - self.pending)])
        return bytes(self.data)


def compress(raw, allow_prune=False):
    """Build the common fields and the two exponent layouts from identical streams."""
    values, slots = retained_weights(raw, allow_prune)
    rows, cols = raw.shape
    groups = cols // 8
    exponents = ((values >> 7) & 255).reshape(rows, groups, 4)
    codes, tree = build_codebook(exponents)
    mantissas = (values & 127).reshape(rows, groups, 4)
    deltas = np.diff(mantissas, axis=2)
    actual_width = np.searchsorted([0, 1, 3, 7, 15, 31, 63, 127], deltas.max(axis=2))
    counts = np.bincount(actual_width.ravel(), minlength=8)
    base = min(range(8), key=lambda b: sum(
        int(n) * ((7 - b).bit_length() + 3 * max(w, b))
        for w, n in enumerate(counts)
    ))
    widths = BitWriter()
    mantissa = BitWriter()
    mantissa_offsets = [0]
    payloads = [bytearray(), bytearray()]
    payload_offsets = [[0], [0]]
    masks = []
    mask_offsets = [0]
    bounds = []
    valid_bits = np.empty((rows, THREADS), dtype=np.int64)

    for row in range(rows):
        for group in range(groups):
            width = max(int(actual_width[row, group]), base)
            widths.write(width - base, (7 - base).bit_length())
            mantissa.write(mantissas[row, group, 0], 7)
            for delta in deltas[row, group]:
                mantissa.write(delta, width)
        mantissa_offsets.append(mantissa.size)

        streams = []
        for thread in range(THREADS):
            writer = BitWriter()
            for symbol in exponents[row, thread::THREADS].ravel():
                writer.write(*codes[int(symbol)])
            valid_bits[row, thread] = writer.size
            streams.append(writer.finish())
        sizes = list(map(len, streams))
        low, high = min(sizes), max(sizes)
        bounds.append((low, high))
        for column in range(high):
            active = [thread for thread, length in enumerate(sizes) if column < length]
            values_by_thread = {thread: streams[thread][column] for thread in active}
            payloads[0].extend(values_by_thread.get(thread, 0) for thread in range(THREADS))
            payloads[1].extend(values_by_thread.values())
            if column >= low:
                masks.append(sum(1 << thread for thread in active))
        for payload, offsets in zip(payloads, payload_offsets):
            offsets.append(len(payload))
        mask_offsets.append(len(masks))

    common = {
        "version": np.int64(VERSION), "shape": np.asarray(raw.shape, dtype=np.int64),
        "tree": tree, "base_width": np.uint8(base),
        "widths": np.frombuffer(widths.finish(), dtype=np.uint8),
        "mantissa": np.frombuffer(mantissa.finish(), dtype=np.uint8),
        "mantissa_offsets": np.asarray(mantissa_offsets, dtype=np.int64),
        "slots": slots,
        "signs": np.packbits((values >> 15).ravel().astype(np.uint8)),
    }
    padded = dict(common, layout=np.uint8(0),
                  payload=np.frombuffer(payloads[0], dtype=np.uint8),
                  payload_offsets=np.asarray(payload_offsets[0], dtype=np.int64))
    compact = dict(common, layout=np.uint8(1),
                   payload=np.frombuffer(payloads[1], dtype=np.uint8),
                   payload_offsets=np.asarray(payload_offsets[1], dtype=np.int64),
                   bounds=np.asarray(bounds, dtype=np.uint32),
                   masks=np.asarray(masks, dtype=np.uint32),
                   mask_offsets=np.asarray(mask_offsets, dtype=np.int64))
    return padded, compact, valid_bits


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", choices=("compact", "padded"), default="compact")
    parser.add_argument("--allow-prune", action="store_true")
    args = parser.parse_args()

    raw = load_weights(args.matrix)
    print(f"Compressing {raw.shape} BF16 weights", flush=True)
    padded, compact, _ = compress(raw, args.allow_prune)
    archive = compact if args.layout == "compact" else padded
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez(output, **archive)
    print(f"Saved {args.layout} archive to {args.output}")


if __name__ == "__main__":
    main()
