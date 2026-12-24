"""Inference-only PyTorch Linear backed by a version4 IASDC archive."""

from functools import lru_cache
from pathlib import Path

import cupy as cp
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from compress import THREADS, VERSION


# Signed int32 views preserve uint32 mask and bound bits across DLPack.
KERNEL_FIELDS = (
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
COMPACT_FIELDS = {"bounds", "masks", "mask_offsets"}


@lru_cache(maxsize=None)
def _decode_kernel(device_index):
    with cp.cuda.Device(device_index):
        source = Path(__file__).with_name("decompress_cuda.cu").read_text(encoding="utf-8")
        return cp.RawKernel(source, "decode")


class IASDCLinear(nn.Module):
    """Restore a temporary BF16 weight on CUDA and apply an ordinary Linear."""

    def __init__(self, archive_path, *, device, bias=None, check_errors=True):
        super().__init__()
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("IASDCLinear requires a CUDA device")

        with np.load(archive_path, allow_pickle=False) as archive:
            if int(archive["version"]) != VERSION:
                raise ValueError("Unsupported IASDC archive version")
            self.out_features, self.in_features = map(int, archive["shape"])
            self.layout = int(archive["layout"])
            self.base_width = int(archive["base_width"])
            if (
                self.out_features < 1 or self.in_features < 8 or self.in_features % 8
                or self.layout not in (0, 1) or not 0 <= self.base_width <= 7
            ):
                raise ValueError("Invalid IASDC archive metadata")

            for name, dtype in KERNEL_FIELDS:
                if self.layout == 0 and name in COMPACT_FIELDS:
                    data = np.zeros(1, dtype=dtype)
                else:
                    data = np.ascontiguousarray(archive[name], dtype=dtype)
                if dtype == np.uint32:
                    data = data.view(np.int32)
                self.register_buffer(f"_packed_{name}", torch.from_numpy(data).to(device))

        if bias is not None:
            if bias.shape != (self.out_features,) or bias.dtype != torch.bfloat16:
                raise ValueError("Expected the original BF16 Linear bias")
            bias = bias.detach().to(device=device, copy=True)
        self.register_buffer("bias", bias)
        self.check_errors = check_errors
        self.eval()

    @classmethod
    def from_linear(cls, linear, archive_path, *, device=None, check_errors=True):
        """Construct the replacement and preserve the original Linear bias."""
        with np.load(archive_path, allow_pickle=False) as archive:
            expected_shape = (linear.out_features, linear.in_features)
            if tuple(map(int, archive["shape"])) != expected_shape:
                raise ValueError(f"Archive shape must match Linear weight shape {expected_shape}")
        return cls(
            archive_path,
            device=linear.weight.device if device is None else device,
            bias=linear.bias,
            check_errors=check_errors,
        )

    @torch.no_grad()
    def decompress_weight(self):
        """Return a dense BF16 weight on the current PyTorch CUDA stream."""
        device = self._packed_payload.device
        if device.type != "cuda":
            raise RuntimeError("Move IASDCLinear buffers to CUDA before inference")
        stream = torch.cuda.current_stream(device)
        kernel = _decode_kernel(device.index)
        # The kernel writes retained positions only. Sparse positions start at zero.
        output_bits = torch.zeros(
            (self.out_features, self.in_features), device=device, dtype=torch.int16
        )
        errors = torch.zeros(self.out_features, device=device, dtype=torch.int32)
        packed = [getattr(self, f"_packed_{name}") for name, _ in KERNEL_FIELDS]

        with cp.cuda.Device(device.index), cp.cuda.ExternalStream(stream.cuda_stream):
            for tensor in packed:
                tensor.record_stream(stream)
            inputs = [cp.from_dlpack(tensor) for tensor in packed]
            kernel(
                (self.out_features,),
                (THREADS,),
                (*inputs, np.int32(self.in_features // 8), np.int32(self.base_width),
                 np.int32(self.layout), cp.from_dlpack(output_bits), cp.from_dlpack(errors)),
            )

        if self.check_errors and errors.any().item():
            raise RuntimeError("IASDC CUDA kernel reported a decompression error")
        return output_bits.view(torch.bfloat16)

    @torch.no_grad()
    def forward(self, x):
        if x.dtype != torch.bfloat16 or x.device != self._packed_payload.device:
            raise ValueError("Expected BF16 input on the same CUDA device as IASDCLinear")
        return F.linear(x, self.decompress_weight(), self.bias)
