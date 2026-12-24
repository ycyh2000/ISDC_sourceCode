"""Benchmark uncompressed BF16 OPT-30B with disk-to-CPU weight prefetch."""
import argparse
import json
from math import prod
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from zipfile import is_zipfile

import torch
from torch import nn

PROJECTION = re.compile(
    r"model\.decoder\.layers\.(?P<block>\d+)\.(self_attn\.(q|k|v|out)_proj|fc[12])"
)


def read_shard_header(path):
    with path.open("rb") as source:
        prefix = source.read(8)
        header_size = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 0 < header_size <= 100_000_000:
            raise ValueError(f"{path}: invalid safetensors header length")
        header = source.read(header_size)
        if len(header) != header_size:
            raise ValueError(f"{path}: truncated safetensors header")
    entries = json.loads(header)
    entries.pop("__metadata__", None)
    return 8 + header_size, entries, path.stat().st_size


def read_cpu_tensor(path, header, key):
    data_start, entries, file_size = header
    entry = entries[key]
    dtypes = {"BF16": (torch.bfloat16, 2), "F16": (torch.float16, 2),
              "F32": (torch.float32, 4), "F64": (torch.float64, 8)}
    if entry["dtype"] not in dtypes:
        raise ValueError(f"{path}: unsupported dtype for {key}: {entry['dtype']}")
    dtype, itemsize = dtypes[entry["dtype"]]
    shape = tuple(entry["shape"])
    start, end = entry["data_offsets"]
    if (any(type(n) is not int or n < 0 for n in shape)
            or not 0 <= start <= end <= file_size - data_start
            or end - start != prod(shape) * itemsize):
        raise ValueError(f"{path}: invalid tensor shape or byte range for {key}")
    if end == start:
        return torch.empty(shape, dtype=torch.bfloat16, device="cpu")
    data = bytearray(end - start)
    with path.open("rb") as source:
        source.seek(data_start + start)
        view = memoryview(data)
        received = 0
        while received < len(view):
            count = source.readinto(view[received:])
            if not count:
                raise EOFError(f"{path}: incomplete tensor read for {key}")
            received += count
    return torch.frombuffer(data, dtype=dtype).reshape(shape).to(dtype=torch.bfloat16)


def checkpoint_source_key(key, available, tied_embeddings=False):
    candidates = [key]
    if key.startswith("model."):
        candidates.append(key.removeprefix("model."))
    if key.startswith("model.decoder.final_layer_norm."):
        legacy = key.replace("decoder.final_layer_norm.", "decoder.layer_norm.", 1)
        candidates.extend((legacy, legacy.removeprefix("model.")))
    if tied_embeddings and key == "model.decoder.embed_tokens.weight":
        candidates.append("lm_head.weight")
    return next((candidate for candidate in candidates if candidate in available), None)


def archive_for(directory, name):
    for stem in (name, name.replace(".", "_")):
        for suffix in (".npz", ".weight.npz"):
            path = directory / (stem + suffix)
            if path.is_file():
                return path
    return None


class DiskModule(nn.Module):
    def __init__(self, module, keys, scheduler):
        super().__init__()
        self.module = module
        self.keys = keys
        self.scheduler = scheduler

    def read(self):
        state = {name: self.scheduler.read_tensor(key) for name, key in self.keys.items()}
        if self.scheduler.pin_memory:
            state = {name: tensor.pin_memory() for name, tensor in state.items()}
        return state

    def forward(self, x, *args, **kwargs):
        state = self.scheduler.acquire(self, x.device)
        if self.module.bias is not None:
            state["bias"] = self.module.bias
        return torch.func.functional_call(self.module, state, (x, *args), kwargs, strict=True)


class DiskStaging:
    def __init__(self, executor, files, headers, cache_limit, debug_reads, pin_memory=False):
        self.executor = executor
        self.files = files
        self.headers = headers
        self.mapped_shards = {}
        self.legacy_path = None
        self.legacy_state = None
        self.debug_reads = debug_reads
        self.pin_memory = pin_memory
        self.cache_limit = cache_limit
        self.cache = {}
        self.cache_bytes = 0
        self.order = []
        self.pending = None

    def read_tensor(self, key):
        path = self.files[key]
        if self.debug_reads:
            print(f"Reading checkpoint tensor: {key} | shard: {path}", flush=True)
        if path in self.headers:
            return read_cpu_tensor(path, self.headers[path], key)
        if path not in self.mapped_shards and path != self.legacy_path:
            if is_zipfile(path):
                self.mapped_shards[path] = torch.load(
                    path, map_location="cpu", weights_only=True, mmap=True
                )
            else:
                self.legacy_state = None
                self.legacy_path = None
                self.legacy_state = torch.load(path, map_location="cpu", weights_only=True)
                self.legacy_path = path
        state = self.mapped_shards[path] if path in self.mapped_shards else self.legacy_state
        if key not in state:
            raise KeyError(f"{path}: checkpoint index refers to missing tensor {key!r}")
        # Copy ensures RAM cache entries own their storage instead of retaining file mappings.
        return state[key].to(dtype=torch.bfloat16, copy=True)

    def cache_if_fits(self, module):
        size = module.module.weight.numel() * 2
        if size <= self.cache_limit - self.cache_bytes:
            self.cache[module] = module.read()
            self.cache_bytes += size

    def begin(self, discover):
        self.index = self.loads = self.h2d_bytes = 0
        self.discover = discover
        if not discover:
            self.submit()

    def submit(self):
        if self.index < len(self.order):
            module = self.order[self.index]
            if module not in self.cache:
                self.pending = self.executor.submit(module.read)
                self.loads += 1

    def acquire(self, module, device):
        if self.discover:
            self.order.append(module)
        elif self.index >= len(self.order) or self.order[self.index] is not module:
            raise RuntimeError("OPT-30B module execution order changed")

        if module in self.cache:
            cpu = self.cache[module]
        elif self.discover:
            cpu = module.read()
            self.loads += 1
        else:
            cpu = self.pending.result()
            self.pending = None

        self.index += 1
        if not self.discover:
            self.submit()
        self.h2d_bytes += sum(t.numel() * t.element_size() for t in cpu.values())
        return {name: tensor.to(device, non_blocking=False) for name, tensor in cpu.items()}

    def end(self):
        if self.index != len(self.order):
            raise RuntimeError("OPT-30B module execution count changed")


def load_model(args, device, executor):
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers import AutoModelForCausalLM, OPTConfig

    config_path = args.model / "config.json"
    config_data = json.loads(config_path.read_text(encoding="utf-8-sig"))
    model_type = config_data.get("model_type")
    if model_type != "opt":
        raise ValueError(f"{config_path}: expected model_type=opt, got {model_type!r}")
    config = OPTConfig.from_dict(config_data)
    config.use_cache = False
    safe_index = args.model / "model.safetensors.index.json"
    safe_file = args.model / "model.safetensors"
    bin_index = args.model / "pytorch_model.bin.index.json"
    if safe_index.is_file() or bin_index.is_file() and not safe_file.is_file():
        index = safe_index if safe_index.is_file() else bin_index
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        files = {key: args.model / filename for key, filename in weight_map.items()}
    elif safe_file.is_file():
        files = dict.fromkeys(read_shard_header(safe_file)[1], safe_file)
    else:
        raise FileNotFoundError(f"No supported checkpoint found in {args.model}")
    headers = {path: read_shard_header(path) for path in set(files.values())
               if path.suffix == ".safetensors"}
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    staging = DiskStaging(
        executor, files, headers, args.ram_cache_mib * 2**20, args.debug_reads,
        pin_memory=args.pin_memory,
    )
    print(f"Offloaded host weights: {'pinned' if staging.pin_memory else 'pageable'} memory", flush=True)

    def checkpoint_key(key):
        if key == "lm_head.weight" and config.tie_word_embeddings:
            key = "model.decoder.embed_tokens.weight"
        source = checkpoint_source_key(key, files, config.tie_word_embeddings)
        if source is None:
            raise FileNotFoundError(f"Missing checkpoint tensor: {key}")
        return source

    blocks = args.offload_blocks
    if blocks is not None and not 0 <= blocks <= config.num_hidden_layers:
        raise ValueError(f"--offload-blocks must be between 0 and {config.num_hidden_layers}")
    first_offloaded = 0 if blocks is None else config.num_hidden_layers - blocks
    matches = {}
    missing = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        projection = PROJECTION.fullmatch(name)
        selected = projection is not None and int(projection["block"]) >= first_offloaded
        if not selected and not (blocks is None and name == "lm_head"):
            continue
        path = archive_for(args.archives, name)
        if path is not None:
            matches[name] = path
        elif blocks is not None:
            missing.append(name)
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} selected projection archives: {missing[:5]}")
    if blocks != 0 and not matches:
        raise FileNotFoundError(f"No IASDC projection archives matched under {args.archives}")
    if blocks is not None:
        print(f"Decoder blocks selected for offload: {blocks}/{config.num_hidden_layers}",
              flush=True)

    print(f"Matched {len(matches)} Linear weights for offload; remaining parameters on {device}",
          flush=True)
    for name, mod in list(model.named_modules()):
        params = dict(mod.named_parameters(recurse=False))
        for field in params:
            if name in matches and field == "weight":
                continue
            if config.tie_word_embeddings and name == "lm_head" and field == "weight":
                continue
            key = f"{name}.{field}" if name else field
            tensor = staging.read_tensor(checkpoint_key(key))
            set_module_tensor_to_device(model, key, device, value=tensor, dtype=torch.bfloat16)
            del tensor
        if name in matches:
            wrapper = DiskModule(mod, {"weight": checkpoint_key(f"{name}.weight")}, staging)
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, wrapper)
            staging.cache_if_fits(wrapper)

    if config.tie_word_embeddings and "lm_head" not in matches:
        model.tie_weights()
    for name, value in list(model.named_buffers()):
        parent, _, child = name.rpartition(".")
        if value.is_meta:
            raise ValueError(f"Uninitialized model buffer: {name}")
        setattr(model.get_submodule(parent), child, value.to(device))
    if len(staging.cache) == len(matches):
        staging.mapped_shards.clear()
        staging.legacy_state = None
        staging.legacy_path = None
    count = sum(isinstance(mod, DiskModule) for mod in model.modules())
    print(f"Streamed modules: {count}, RAM cache: {staging.cache_bytes / 2**20:.2f} MiB", flush=True)
    return model.eval(), staging


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--pin-memory", action="store_true",
                        help="Store offloaded weights in pinned CPU memory.")
    parser.add_argument("--ram-cache-mib", type=int, default=0)
    parser.add_argument("--offload-blocks", type=int,
                        help="Offload the last N decoder blocks. Omit to match all archives.")
    parser.add_argument("--archives", type=Path, default=Path("compressed/opt-30b"),
                        help="IASDC archive directory used only to match offloaded Linear names.")
    parser.add_argument("--debug-reads", action="store_true", help="Print checkpoint tensor and shard names.")
    args = parser.parse_args()
    if args.offload_blocks != 0 and not args.archives.is_dir():
        parser.error(f"Archive directory not found: {args.archives}")
    if min(args.batch_size, args.seq_len, args.iters) < 1 or min(args.warmup, args.ram_cache_mib) < 0:
        parser.error("Invalid benchmark dimensions or iteration counts")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    torch.cuda.set_device(device)
    device = torch.device("cuda", torch.cuda.current_device())
    print(f"Loading OPT-30B on {torch.cuda.get_device_name(device)}", flush=True)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="opt-bf16") as pool:
        model, staging = load_model(args, device, pool)
        print(f"GPU memory after loading: {torch.cuda.memory_allocated(device) / 2**20:.2f} MiB",
              flush=True)
        generator = torch.Generator().manual_seed(0)
        ids = torch.randint(model.config.vocab_size, (args.batch_size, args.seq_len),
                            generator=generator).to(device)

        def forward(discover=False):
            staging.begin(discover)
            output = model(input_ids=ids, use_cache=False)
            torch.cuda.synchronize(device)
            staging.end()
            return output

        print("Discovering execution order (untimed)", flush=True)
        forward(discover=True)
        print(f"Batch size: {args.batch_size}, sequence length: {args.seq_len}, KV cache: disabled")
        print(f"Warmup: {args.warmup}, measured iterations: {args.iters}", flush=True)
        for _ in range(args.warmup):
            forward()
        torch.cuda.reset_peak_memory_stats(device)
        elapsed = []
        h2d_bytes = set()
        loads = set()
        for i in range(args.iters):
            start = perf_counter()
            forward()
            elapsed.append(perf_counter() - start)
            h2d_bytes.add(staging.h2d_bytes)
            loads.add(staging.loads)
            print(f"Measured {i + 1}/{args.iters}: {elapsed[-1] * 1000:.3f} ms", flush=True)
        rate = [ids.numel() / t for t in elapsed]
        print(f"Latency mean: {mean(elapsed) * 1000:.3f} ms")
        print(f"Latency std: {stdev(elapsed) * 1000 if len(elapsed) > 1 else 0:.3f} ms")
        print(f"Throughput mean: {mean(rate):.3f} tokens/s")
        print(f"Throughput std: {stdev(rate) if len(rate) > 1 else 0:.3f} tokens/s")
        print(f"Peak memory: {torch.cuda.max_memory_allocated(device) / 2**20:.2f} MiB")
        print(f"Weight H2D bytes/forward: {', '.join(map(str, sorted(h2d_bytes)))}")
        print(f"Checkpoint module loads/forward: {', '.join(map(str, sorted(loads)))}")


if __name__ == "__main__":
    main()



# CUDA_VISIBLE_DEVICES=5 python -X faulthandler -u opt30b_cpu_inference_pinned.py \
#   --model /data/ycyh/ISDC_new/models/opt-30b \
#   --archives ./compressed/opt-30b \
#   --offload-blocks 9 --ram-cache-mib 65536 --pin-memory \
#   --device cuda:0 --batch-size 1 --seq-len 128 \
#   --warmup 1 --iters 3 2>&1 | tee ./opt30b_cpu_pinned_offload9_bs1_smoke.log
