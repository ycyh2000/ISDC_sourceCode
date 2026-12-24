"""Disk-backed IASDC Linear and one-projection CPU prefetch."""
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn
from torch.nn import functional as F

from decompress import decode_cuda, load_archive


class IASDCLinear(nn.Module):
    def __init__(self, path, shape, staging, bias):
        super().__init__()
        self.path = path
        self.shape = shape
        self.out_features, self.in_features = shape
        self.staging = staging
        self.bias = nn.Parameter(
            torch.empty(shape[0], device="meta", dtype=torch.bfloat16), requires_grad=False
        ) if bias else None

    def read_archive(self):
        shape, base, arrays = load_archive(self.path)
        if shape != self.shape:
            raise ValueError(f"{self.path}: expected {self.shape}, got {shape}")
        return base, arrays

    def forward(self, x):
        if x.device.type != "cuda" or x.dtype != torch.bfloat16:
            raise ValueError("IASDCLinear expects CUDA BF16 activations")
        base, packed = self.staging.acquire(self, x.device)
        weight = decode_cuda(self.shape, base, packed)
        return F.linear(x, weight, self.bias)


class DiskStaging:
    """Keep one future and at most one additional archive being uploaded."""

    def __init__(self, executor, cache_limit):
        self.executor = executor
        self.cache_limit = cache_limit
        self.cache = {}
        self.cache_bytes = 0
        self.order = []
        self.pending = None

    def cache_if_fits(self, module):
        remaining = self.cache_limit - self.cache_bytes
        if remaining <= 0 or module.path.stat().st_size > remaining:
            return
        payload = module.read_archive()
        size = sum(a.nbytes for a in payload[1])
        if size <= remaining:
            self.cache[module] = payload
            self.cache_bytes += size

    def begin(self, discover):
        self.index = 0
        self.h2d_bytes = 0
        self.npz_reads = 0
        self.discover = discover
        if not discover:
            if not self.order:
                raise RuntimeError("Run the discovery forward first")
            self.submit(0)

    def submit(self, index):
        if index < len(self.order):
            module = self.order[index]
            if module not in self.cache:
                self.pending = self.executor.submit(module.read_archive)
                self.npz_reads += 1

    def acquire(self, module, device):
        if self.discover:
            self.order.append(module)
        elif self.index >= len(self.order) or self.order[self.index] is not module:
            raise RuntimeError(f"Llama Linear execution order changed at {module.path}")

        if module in self.cache:
            base, arrays = self.cache[module]
        elif self.discover:
            base, arrays = module.read_archive()
            self.npz_reads += 1
        else:
            base, arrays = self.pending.result()
            self.pending = None

        self.index += 1
        if not self.discover:
            self.submit(self.index)

        # The next archive loads on the worker while this thread stages and decodes.
        packed = tuple(torch.from_numpy(a).to(device, non_blocking=False) for a in arrays)
        self.h2d_bytes += sum(a.nbytes for a in arrays)
        return base, packed

    def end(self):
        if self.index != len(self.order):
            raise RuntimeError("Llama Linear execution count changed")
