"""Decode padded and compact IASDC exponent archives."""
from pathlib import Path

import numpy as np

from compress import THREADS, VERSION


def read_bits(data, position, width):
    value = 0
    for bit in range(position, position + width):
        value = (value << 1) | ((int(data[bit // 8]) >> (7 - bit % 8)) & 1)
    return value


def exponent_bytes(archive, row):
    """Recover the ordered bytes of each thread from the archived block."""
    start, end = map(int, archive["payload_offsets"][row:row + 2])
    data = archive["payload"][start:end]
    if not int(archive["layout"]):
        return data.reshape(-1, THREADS).T

    low, high = map(int, archive["bounds"][row])
    start, end = map(int, archive["mask_offsets"][row:row + 2])
    masks = archive["masks"][start:end]
    if len(masks) != high - low:
        raise ValueError(f"Block {row}: invalid mask count")
    streams = [bytearray(data[thread:low * THREADS:THREADS].tobytes())
               for thread in range(THREADS)]
    cursor = low * THREADS
    for mask in masks:
        mask = int(mask)
        for thread in range(THREADS):
            if mask & (1 << thread):
                offset = (mask & ((1 << thread) - 1)).bit_count()
                streams[thread].append(int(data[cursor + offset]))
        cursor += mask.bit_count()
    if cursor != len(data):
        raise ValueError(f"Block {row}: invalid compact payload size")
    return streams


def decode_exponents(data, tree, count):
    cursor = 0
    for _ in range(count):
        node = 0
        while tree[node, 2] < 0:
            if cursor >= len(data) * 8:
                raise ValueError("Truncated exponent stream")
            node = int(tree[node, read_bits(data, cursor, 1)])
            cursor += 1
            if node < 0:
                raise ValueError("Invalid Huffman code")
        yield int(tree[node, 2])


def decompress_cpu(archive):
    if int(archive["version"]) != VERSION:
        raise ValueError("Unsupported archive version")
    rows, cols = map(int, archive["shape"])
    groups = cols // 8
    output = np.zeros((rows, cols), dtype=np.uint16)
    base = int(archive["base_width"])
    width_bits = (7 - base).bit_length()
    for row in range(rows):
        streams = exponent_bytes(archive, row)
        decoders = [decode_exponents(streams[t], archive["tree"],
                                    4 * len(range(t, groups, THREADS)))
                    for t in range(THREADS)]
        cursor = int(archive["mantissa_offsets"][row])
        for group in range(groups):
            group_id = row * groups + group
            width = base + read_bits(archive["widths"], group_id * width_bits, width_bits)
            mantissa = read_bits(archive["mantissa"], cursor, 7)
            cursor += 7
            for i in range(4):
                if i:
                    mantissa += read_bits(archive["mantissa"], cursor, width)
                    cursor += width
                slot = int(archive["slots"][group_id, i])
                sign = read_bits(archive["signs"], 4 * group_id + i, 1)
                exponent = next(decoders[group % THREADS])
                output[row, group * 8 + slot] = (sign << 15) | (exponent << 7) | mantissa
        if cursor != int(archive["mantissa_offsets"][row + 1]):
            raise ValueError(f"Block {row}: invalid mantissa length")
    return output


def decompress_cuda(archive, device=0):
    """Return a CuPy uint16 matrix of restored BF16 bit patterns."""
    import cupy as cp

    if int(archive["version"]) != VERSION:
        raise ValueError("Unsupported archive version")
    rows, cols = map(int, archive["shape"])
    with cp.cuda.Device(device):
        source = Path(__file__).with_name("decompress_cuda.cu").read_text()
        kernel = cp.RawKernel(source, "decode")
        names = ("tree", "widths", "mantissa", "mantissa_offsets", "slots",
                 "signs", "payload", "payload_offsets", "bounds", "masks", "mask_offsets")
        arrays = [cp.asarray(archive[name]) if name in archive
                  else cp.empty(1, dtype=np.int64) for name in names]
        output = cp.zeros((rows, cols), dtype=cp.uint16)
        errors = cp.zeros(rows, dtype=cp.int32)
        kernel((rows,), (THREADS,), (*arrays, np.int32(cols // 8),
               np.int32(archive["base_width"]), np.int32(archive["layout"]), output, errors))
        failed = np.flatnonzero(errors.get())
        if failed.size:
            raise ValueError(f"CUDA decode failed in block {failed[0]}")
        return output


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--verify", type=Path, help="Reference JSON or uint16 NPY matrix")
    args = parser.parse_args()

    with np.load(args.archive, allow_pickle=False) as source:
        archive = dict(source)
    if args.backend == "cuda":
        restored = decompress_cuda(archive, args.device).get()
    else:
        restored = decompress_cpu(archive)

    if args.verify is not None:
        from compress import load_weights

        expected = load_weights(args.verify)
        if restored.shape != expected.shape or not np.array_equal(restored, expected):
            raise SystemExit("BF16 bit-exact verification failed")
        print("PASS BF16 bit-exact verification")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.save(output, restored, allow_pickle=False)
    print(f"Saved {restored.shape} raw BF16 bit patterns to {args.output}")


if __name__ == "__main__":
    main()
