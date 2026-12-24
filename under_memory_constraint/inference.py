"""Run BF16 prefill with IASDC Linear replacements and optional H2D prefetch."""
import argparse
import re
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from compress import safe_weights
from decompress import decode_cuda, load_archive


class IASDCLinear(nn.Module):
    def __init__(self, path, shape, device, offload, bias):
        super().__init__()
        self.shape, self.base, arrays = load_archive(path)
        if self.shape != shape:
            raise ValueError(f"{path}: archive shape must be {shape}")
        tensors = tuple(torch.from_numpy(a) for a in arrays)
        self.host = tuple(t.pin_memory() for t in tensors) if offload else ()
        self.device = device
        self.payload_names = tuple(f"packed_{i}" for i in range(len(tensors)))
        if not offload:
            for name, tensor in zip(self.payload_names, tensors):
                self.register_buffer(name, tensor.to(device), persistent=False)
        self.bias = nn.Parameter(torch.empty(shape[0], device="meta", dtype=torch.bfloat16),
                                 requires_grad=False) if bias else None
        self.pipeline = None

    def forward(self, x):
        if self.host:
            tensors = self.pipeline.acquire(self)
        else:
            tensors = tuple(getattr(self, name) for name in self.payload_names)
        weight = decode_cuda(self.shape, self.base, tensors)
        if self.host:
            self.pipeline.release()
        return F.linear(x, weight, self.bias)


class Offload:
    def __init__(self, modules, device):
        self.order = []
        self.device = device
        self.copy_stream = torch.cuda.Stream(device=device)
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.consumed = [torch.cuda.Event(), torch.cuda.Event()]
        self.used = [False, False]
        sizes = [max(t.numel() for t in field) for field in zip(*(m.host for m in modules))]
        self.slots = [tuple(torch.empty(size, dtype=t.dtype, device=device)
                            for size, t in zip(sizes, modules[0].host)) for _ in range(2)]
        for module in modules:
            module.pipeline = self

    def begin(self, prefetch, trace=False):
        self.prefetch = prefetch
        self.trace = trace
        self.index = 0
        self.bytes = 0
        self.compute_stream = torch.cuda.current_stream(self.device)
        if prefetch:
            with torch.cuda.stream(self.copy_stream):
                self.stage(self.order[0], 0, self.copy_stream)

    def stage(self, module, index, stream):
        slot = index % 2
        if self.used[slot]:
            stream.wait_event(self.consumed[slot])
        for dst, src in zip(self.slots[slot], module.host):
            dst[:src.numel()].copy_(src, non_blocking=True)
            self.bytes += src.numel() * src.element_size()
        self.ready[slot].record(stream)

    def acquire(self, module):
        index = self.index
        if self.trace:
            self.order.append(module)
        elif index >= len(self.order) or self.order[index] is not module:
            raise RuntimeError("Offloaded Linear execution order changed")
        if self.prefetch:
            if index + 1 < len(self.order):
                with torch.cuda.stream(self.copy_stream):
                    self.stage(self.order[index + 1], index + 1, self.copy_stream)
            self.compute_stream.wait_event(self.ready[index % 2])
        else:
            self.stage(module, index, self.compute_stream)
        return tuple(dst[:src.numel()] for dst, src in zip(self.slots[index % 2], module.host))

    def release(self):
        slot = self.index % 2
        self.consumed[slot].record(self.compute_stream)
        self.used[slot] = True
        self.index += 1

    def end(self):
        if self.index != len(self.order):
            raise RuntimeError("Offloaded Linear execution count changed")


def archive_for(directory, name):
    for stem in (name, name.replace(".", "_")):
        path = directory / (stem + ".npz")
        if path.is_file():
            return path
    return None


def load_model(args, device):
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    config.use_cache = False
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    packed = {}
    offloaded = []
    if args.mode != "original":
        for name, original in list(model.named_modules()):
            if not isinstance(original, nn.Linear):
                continue
            path = archive_for(args.archives, name)
            if path is None:
                continue
            host = args.mode in ("serial", "prefetch") and re.search(args.offload_regex, name)
            replacement = IASDCLinear(
                path, (original.out_features, original.in_features), device, host,
                original.bias is not None,
            )
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, replacement)
            packed[name + ".weight"] = replacement
            if host:
                offloaded.append(replacement)
        if not packed or (args.mode in ("serial", "prefetch") and not offloaded):
            raise ValueError("No matching compressed Linear layers for this mode")

    parameters = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    expected = parameters | {name for name, _ in model.named_buffers(remove_duplicate=False)}
    loaded = set()
    for file in safe_weights(args.model):
        with safe_open(file, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if key in expected and key not in packed:
                    tensor = shard.get_tensor(key)
                    dtype = torch.bfloat16 if tensor.is_floating_point() and key in parameters else None
                    set_module_tensor_to_device(model, key, device, value=tensor, dtype=dtype)
                    loaded.add(key)
    model.tie_weights()
    for key, tensor in model.named_parameters():
        if tensor.is_meta or tensor.device != device:
            raise RuntimeError(f"Missing checkpoint parameter: {key}")
    for key, value in list(model.named_buffers()):
        if key not in loaded:
            if value.is_meta:
                raise RuntimeError(f"Uninitialized buffer: {key}")
            parent, _, child = key.rpartition(".")
            setattr(model.get_submodule(parent), child, value.to(device))
    print(f"IASDC Linear modules={len(packed)}, offloaded={len(offloaded)}", flush=True)
    return model.eval(), Offload(offloaded, device) if offloaded else None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--mode", choices=("original", "resident", "serial", "prefetch"),
                        default="resident")
    parser.add_argument("--offload-regex", default=".*")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--trace", type=Path, help="Export a separate profiled forward to Chrome trace JSON.")
    args = parser.parse_args()
    if args.mode != "original" and not args.archives:
        parser.error("--archives is required for IASDC modes")
    if min(args.batch_size, args.seq_len, args.iters) < 1 or args.warmup < 0:
        parser.error("Invalid benchmark dimensions or iteration counts")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    torch.cuda.set_device(device)
    device = torch.device("cuda", torch.cuda.current_device())

    stage = "model loading"
    try:
        model, pipeline = load_model(args, device)
        stage = "prefill"
        generator = torch.Generator().manual_seed(0)
        ids = torch.randint(model.config.vocab_size, (args.batch_size, args.seq_len),
                            generator=generator).to(device)

        def forward(trace=False):
            if pipeline:
                pipeline.begin(args.mode == "prefetch" and not trace, trace=trace)
            output = model(input_ids=ids, use_cache=False)
            if pipeline:
                pipeline.end()
            return output

        if pipeline:
            forward(trace=True)
        for _ in range(args.warmup):
            forward()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        elapsed = []
        h2d_bytes = set()
        for _ in range(args.iters):
            start = perf_counter()
            output = forward()
            torch.cuda.synchronize(device)
            elapsed.append(perf_counter() - start)
            h2d_bytes.add(pipeline.bytes if pipeline else 0)
            del output
        rate = [ids.numel() / t for t in elapsed]
        print(f"Latency mean: {mean(elapsed) * 1000:.3f} ms")
        print(f"Latency std: {stdev(elapsed) * 1000 if len(elapsed) > 1 else 0:.3f} ms")
        print(f"Throughput mean: {mean(rate):.3f} tokens/s")
        print(f"Throughput std: {stdev(rate) if len(rate) > 1 else 0:.3f} tokens/s")
        print(f"Peak memory: {torch.cuda.max_memory_allocated(device) / 2**20:.2f} MiB")
        print(f"Weight H2D bytes/forward: {', '.join(map(str, sorted(h2d_bytes)))}")
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            with torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
            ]) as profiler:
                forward()
                torch.cuda.synchronize(device)
            profiler.export_chrome_trace(str(args.trace))
    except torch.cuda.OutOfMemoryError:
        print(f"CUDA OOM during {stage}", flush=True)
        raise


if __name__ == "__main__":
    main()
