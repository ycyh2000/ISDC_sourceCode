"""Decode IASDC archives on CPU for verification or on CUDA for inference."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from compress import FIELDS, FORMAT


def load_archive(path):
    with np.load(path, allow_pickle=False) as source:
        if str(source["format"]) != FORMAT:
            raise ValueError(f"{path}: unsupported archive format")
        shape = tuple(map(int, source["shape"]))
        base = int(source["base"])
        arrays = tuple(np.ascontiguousarray(source[name]) for name in FIELDS)
    rows, cols = shape
    if rows < 1 or cols < 8 or cols % 8 or not 0 <= base <= 7:
        raise ValueError(f"{path}: invalid shape or base")
    groups = rows * (cols // 8)
    offsets = arrays[2]
    if (offsets.dtype != np.int64 or offsets.shape != (rows + 1,) or offsets[0] != 0
            or np.any(np.diff(offsets) < 7 * (cols // 8))
            or np.any(np.diff(offsets) > 28 * (cols // 8))):
        raise ValueError(f"{path}: invalid mantissa offsets")
    lengths = ((groups * (7 - base).bit_length() + 7) // 8,
               (int(offsets[-1]) + 7) // 8, rows + 1, groups * 4,
               (groups + 1) // 2, groups * 4)
    for i, (name, array, size) in enumerate(zip(FIELDS, arrays, lengths)):
        dtype = np.int64 if i == 2 else np.uint8
        if array.shape != (size,) or array.dtype != dtype:
            raise ValueError(f"{path}: invalid {name}")
    if arrays[3].max() > 7:
        raise ValueError(f"{path}: invalid sparse slot")
    return shape, base, arrays


def read_bits(data, offsets, widths):
    offsets, widths = np.broadcast_arrays(offsets, widths)
    values = np.zeros(offsets.shape, np.int64)
    active = widths > 0
    byte, bit = offsets[active] // 8, offsets[active] % 8
    w = widths[active]
    window = data[byte].astype(np.int64) << 8
    crosses = bit + w > 8
    window[crosses] |= data[byte[crosses] + 1]
    values[active] = (window >> (16 - bit - w)) & ((1 << w) - 1)
    return values


def decode_cpu(shape, base, arrays):
    widths, mantissa, offsets, slots, signs, exponents = arrays
    rows, cols = shape
    groups = cols // 8
    width_bits = (7 - base).bit_length()
    output = np.zeros((rows * groups, 8), np.uint16)
    for start_row in range(0, rows, 128):
        end_row = min(start_row + 128, rows)
        first, end = start_row * groups, end_row * groups
        indices = np.arange(first, end)
        w = base + read_bits(widths, indices * width_bits, width_bits)
        lengths = 7 + 3 * w
        starts = offsets[start_row] + np.cumsum(lengths) - lengths
        if not np.array_equal(starts[::groups], offsets[start_row:end_row]) or (
            starts[-1] + lengths[-1] != offsets[end_row]
        ):
            raise ValueError("Invalid mantissa stream")
        head = read_bits(mantissa, starts, 7)
        for i in range(4):
            if i:
                head += read_bits(mantissa, starts + 7 + (i - 1) * w, w)
            symbol = indices * 4 + i
            sign = (signs[symbol // 8] >> (7 - symbol % 8)) & 1
            output[indices, slots[symbol]] = (sign << 15) | (
                exponents[symbol].astype(np.int64) << 7
            ) | head
    return output.reshape(shape)


@lru_cache
def get_kernel(device_id):
    import cupy as cp

    with cp.cuda.Device(device_id):
        source = Path(__file__).with_name("decompress_cuda.cu").read_text()
        return cp.RawKernel(source, "decode_iasdc")


def decode_cuda(shape, base, tensors):
    import cupy as cp
    import torch

    device = tensors[0].device
    stream = torch.cuda.current_stream(device)
    output = torch.zeros(shape, device=device, dtype=torch.int16)
    with cp.cuda.Device(device.index), cp.cuda.ExternalStream(stream.cuda_stream):
        inputs = [cp.from_dlpack(tensor) for tensor in tensors]
        get_kernel(device.index)(
            (shape[0],), (32,),
            (*inputs, np.int32(shape[1] // 8), np.int32(base),
             np.int32((7 - base).bit_length()), cp.from_dlpack(output)),
        )
    return output.view(torch.bfloat16)


def main():
    import argparse
    from compress import load_weights

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    shape, base, arrays = load_archive(args.archive)
    if args.backend == "cpu":
        result = decode_cpu(shape, base, arrays)
    else:
        import torch

        tensors = [torch.from_numpy(array).to(args.device) for array in arrays]
        output = decode_cuda(shape, base, tensors)
        result = output.view(torch.int16).cpu().numpy().view(np.uint16)
    if args.verify:
        np.testing.assert_array_equal(result, load_weights(args.verify))
        print("PASS BF16 bit-exact verification")
    if args.output:
        np.save(args.output, result)
    print(f"Decoded {shape} using {args.backend}")


if __name__ == "__main__":
    main()
