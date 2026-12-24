"""Run Qwen2.5-7B BF16 IASDC prefill with disk-to-CPU prefetch."""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from zipfile import is_zipfile

import torch
from torch import nn
from torch.nn import functional as F

from iasdc_linear import IASDCLinear

from compress import safe_weights
from decompress import decode_cuda


def archive_for(directory, name):
    for stem in (name, name.replace(".", "_")):
        for suffix in (".npz", ".weight.npz"):
            path = directory / (stem + suffix)
            if path.is_file():
                return path
    return None


def checkpoint_source_key(key, available, tied_embeddings=False):
    candidates = [key]
    if key.startswith("model."):
        candidates.append(key.removeprefix("model."))
    if tied_embeddings and key == "model.embed_tokens.weight":
        candidates.append("lm_head.weight")
    return next((candidate for candidate in candidates if candidate in available), None)


def checkpoint_tensors(directory, expected, tied_embeddings=False):
    safe_index = directory / "model.safetensors.index.json"
    safe_file = directory / "model.safetensors"
    if safe_index.is_file() or safe_file.is_file():
        from safetensors import safe_open

        weight_map = (
            json.loads(safe_index.read_text(encoding="utf-8"))["weight_map"]
            if safe_index.is_file() else None
        )
        for file in safe_weights(directory):
            with safe_open(file, framework="pt", device="cpu") as shard:
                available = weight_map if weight_map is not None else set(shard.keys())
                shard_keys = set(shard.keys())
                for key in sorted(expected):
                    source = checkpoint_source_key(key, available, tied_embeddings)
                    if source in shard_keys:
                        yield key, shard.get_tensor(source)
        return

    index = directory / "pytorch_model.bin.index.json"
    by_file = {}
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        for key in sorted(expected):
            source = checkpoint_source_key(key, weight_map, tied_embeddings)
            if source is not None:
                by_file.setdefault(directory / weight_map[source], []).append((key, source))
        if not by_file:
            raise RuntimeError(f"No model parameters matched {index}. "
                               f"Example checkpoint keys: {list(weight_map)[:8]}")
        print(f"Qwen2 checkpoint index: {sum(map(len, by_file.values()))} matched tensors "
              f"in {len(by_file)} shards", flush=True)
    elif (directory / "pytorch_model.bin").is_file():
        by_file[directory / "pytorch_model.bin"] = None
    else:
        raise FileNotFoundError(f"No Safetensors or PyTorch checkpoint found in {directory}")

    for file, keys in by_file.items():
        print(f"Reading {file.name}", flush=True)
        # Legacy serialization requires loading one full shard into CPU memory.
        state = torch.load(file, map_location="cpu", weights_only=True, mmap=is_zipfile(file))
        if keys is None:
            keys = [(key, checkpoint_source_key(key, state, tied_embeddings))
                    for key in sorted(expected)]
        for key, source in keys:
            if source is not None:
                if source not in state:
                    raise KeyError(f"{file}: index names {source!r}, but it is absent from the shard")
                yield key, state[source]
        del state


class DiskStaging:
    """Keep one future and at most one additional archive being uploaded."""

    def __init__(self, executor, cache_limit, pin_memory):
        self.executor = executor
        self.pin_memory = pin_memory
        self.cache_limit = cache_limit
        self.cache = {}
        self.cache_bytes = 0
        self.order = []
        self.pending = None

    def read_payload(self, module):
        base, arrays = module.read_archive()
        tensors = tuple(torch.from_numpy(array) for array in arrays)
        if self.pin_memory:
            tensors = tuple(tensor.pin_memory() for tensor in tensors)
        return base, tensors

    def cache_if_fits(self, module):
        remaining = self.cache_limit - self.cache_bytes
        if remaining <= 0 or module.path.stat().st_size > remaining:
            return
        payload = self.read_payload(module)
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
                self.pending = self.executor.submit(self.read_payload, module)
                self.npz_reads += 1

    def acquire(self, module, device):
        if self.discover:
            self.order.append(module)
        elif self.index >= len(self.order) or self.order[self.index] is not module:
            raise RuntimeError(f"Qwen2 Linear execution order changed at {module.path}")

        if module in self.cache:
            base, tensors = self.cache[module]
        elif self.discover:
            base, tensors = self.read_payload(module)
            self.npz_reads += 1
        else:
            base, tensors = self.pending.result()
            self.pending = None

        self.index += 1
        if not self.discover:
            self.submit(self.index)

        # The next archive loads on the worker while this thread stages and decodes.
        packed = tuple(tensor.to(device, non_blocking=False) for tensor in tensors)
        self.h2d_bytes += sum(tensor.nbytes for tensor in tensors)
        return base, packed

    def end(self):
        if self.index != len(self.order):
            raise RuntimeError("Qwen2 Linear execution count changed")


class ResidentIASDCLinear(IASDCLinear):
    """Keep packed arrays on CUDA and decode a temporary weight per forward."""

    def __init__(self, path, shape, device, bias):
        super().__init__(path, shape, staging=None, bias=bias)
        self.base, arrays = self.read_archive()
        self.packed_names = tuple(f"packed_{i}" for i in range(len(arrays)))
        for name, array in zip(self.packed_names, arrays):
            self.register_buffer(name, torch.from_numpy(array).to(device), persistent=False)

    def forward(self, x):
        packed = tuple(getattr(self, name) for name in self.packed_names)
        if x.dtype != torch.bfloat16 or x.device != packed[0].device:
            raise ValueError("Expected BF16 activations on the packed weight device")
        return F.linear(x, decode_cuda(self.shape, self.base, packed), self.bias)


def load_model(args, device, staging):
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers import AutoModelForCausalLM, Qwen2Config

    config_path = args.model / "config.json"
    config_data = json.loads(config_path.read_text(encoding="utf-8-sig"))
    model_type = config_data.get("model_type")
    if model_type != "qwen2":
        raise ValueError(f"{config_path}: expected model_type=qwen2, got {model_type!r}")
    config = Qwen2Config.from_dict(config_data)
    blocks = args.offload_blocks
    if blocks is not None and not 0 <= blocks <= config.num_hidden_layers:
        raise ValueError(f"--offload-blocks must be between 0 and {config.num_hidden_layers}")
    first_offloaded = 0 if blocks is None else config.num_hidden_layers - blocks
    config.use_cache = False
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    replacements = []
    missing = []
    for name, original in model.named_modules():
        if not isinstance(original, nn.Linear):
            continue
        is_projection = re.fullmatch(
            r"model\.layers\.(?P<block>\d+)\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
            name,
        )
        if not is_projection and name != "lm_head":
            continue
        path = archive_for(args.archives, name)
        if path is None:
            if is_projection:
                missing.append(name)
            continue
        offload = blocks is None or (
            is_projection is not None and int(is_projection["block"]) >= first_offloaded
        )
        replacements.append((name, original, path, offload))
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} projection archives: {missing[:5]}")
    if not replacements:
        raise ValueError("No IASDC Linear archives matched the model")

    offloaded = sum(offload for _, _, _, offload in replacements)
    print(f"IASDC Linear weights: {offloaded} offloaded, "
          f"{len(replacements) - offloaded} GPU-resident", flush=True)
    for name, original, path, offload in replacements:
        shape = (original.out_features, original.in_features)
        bias = original.bias is not None
        if offload:
            replacement = IASDCLinear(path, shape, staging, bias=bias)
            staging.cache_if_fits(replacement)
        else:
            replacement = ResidentIASDCLinear(path, shape, device, bias=bias)
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, replacement)

    print("Loading remaining Qwen2 checkpoint weights", flush=True)
    parameters = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    expected = parameters | {name for name, _ in model.named_buffers(remove_duplicate=False)}
    loaded = set()
    for key, tensor in checkpoint_tensors(args.model, expected, config.tie_word_embeddings):
        dtype = torch.bfloat16 if tensor.is_floating_point() and key in parameters else None
        set_module_tensor_to_device(model, key, device, value=tensor, dtype=dtype)
        loaded.add(key)
        del tensor
    if config.tie_word_embeddings and isinstance(model.lm_head, nn.Linear):
        model.tie_weights()
    for key, tensor in model.named_parameters():
        if tensor.is_meta or tensor.device != device:
            raise RuntimeError(f"Missing checkpoint parameter: {key}")
    for key, value in list(model.named_buffers()):
        if key not in loaded and value.device != device:
            if value.is_meta:
                raise RuntimeError(f"Uninitialized buffer: {key}")
            parent, _, child = key.rpartition(".")
            setattr(model.get_submodule(parent), child, value.to(device))
    print(f"IASDC disk-backed modules: {offloaded - len(staging.cache)}")
    print(f"IASDC RAM cache: {staging.cache_bytes / 2**20:.2f} MiB", flush=True)
    return model.eval(), offloaded


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--archives", type=Path, default=Path("compressed/qwen2.5-7b"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--pin-memory", action="store_true",
                        help="Store offloaded compressed weights in pinned CPU memory.")
    parser.add_argument("--ram-cache-mib", type=int, default=0)
    parser.add_argument("--offload-blocks", type=int,
                        help="Offload the last N decoder blocks. Omit to offload all IASDC modules.")
    args = parser.parse_args()
    if min(args.batch_size, args.seq_len, args.iters) < 1 or min(args.warmup, args.ram_cache_mib) < 0:
        parser.error("Invalid benchmark dimensions or iteration counts")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    torch.cuda.set_device(device)
    device = torch.device("cuda", torch.cuda.current_device())

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-iasdc-npz") as executor:
        staging = DiskStaging(executor, args.ram_cache_mib * 2**20, args.pin_memory)
        print(f"Offloaded host weights: {'pinned' if args.pin_memory else 'pageable'} memory",
              flush=True)
        print(f"Loading Qwen2.5-7B on {torch.cuda.get_device_name(device)}", flush=True)
        model, offloaded = load_model(args, device, staging)
        generator = torch.Generator().manual_seed(0)
        ids = torch.randint(model.config.vocab_size, (args.batch_size, args.seq_len),
                            generator=generator).to(device)

        def forward(discover=False):
            staging.begin(discover or offloaded == 0)
            output = model(input_ids=ids, use_cache=False)
            torch.cuda.synchronize(device)
            staging.end()
            return output

        print("Discovering Linear execution order (untimed)", flush=True)
        forward(discover=True)
        print(f"Batch size: {args.batch_size}, sequence length: {args.seq_len}, KV cache: disabled")
        print(f"Warmup: {args.warmup}, measured iterations: {args.iters}", flush=True)
        for _ in range(args.warmup):
            forward()
        torch.cuda.reset_peak_memory_stats(device)
        elapsed = []
        h2d_bytes = set()
        npz_reads = set()
        for i in range(args.iters):
            start = perf_counter()
            forward()
            elapsed.append(perf_counter() - start)
            h2d_bytes.add(staging.h2d_bytes)
            npz_reads.add(staging.npz_reads)
            print(f"Measured {i + 1}/{args.iters}: {elapsed[-1] * 1000:.3f} ms", flush=True)
        rate = [ids.numel() / t for t in elapsed]
        print(f"Latency mean: {mean(elapsed) * 1000:.3f} ms")
        print(f"Latency std: {stdev(elapsed) * 1000 if len(elapsed) > 1 else 0:.3f} ms")
        print(f"Throughput mean: {mean(rate):.3f} tokens/s")
        print(f"Throughput std: {stdev(rate) if len(rate) > 1 else 0:.3f} tokens/s")
        print(f"Peak memory: {torch.cuda.max_memory_allocated(device) / 2**20:.2f} MiB")
        print(f"Weight H2D bytes/forward: {', '.join(map(str, sorted(h2d_bytes)))}")
        print(f"NPZ loads/forward: {', '.join(map(str, sorted(npz_reads)))}")


if __name__ == "__main__":
    main()



# set -o pipefail
#
# CUDA_VISIBLE_DEVICES=5 python -X faulthandler -u \
#   qwen7b_iasdc_inference.py \
#   --model /data/ycyh/ISDC_new/models/Qwen2.5-7B \
#   --archives /data/ycyh/ISDC_new/under_memory_constraint/compressed/qwen7b\
#   --offload-blocks 0 --pin-memory \
#   --device cuda:0 --batch-size 1 --seq-len 128 \
#   --warmup 1 --iters 3 \
#   2>&1 | tee qwen25_7b_iasdc_pinned_offload9_bs1_smoke.log