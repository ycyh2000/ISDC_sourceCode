"""Benchmark Llama with archive-backed IASDC Linear replacements."""
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)


def get_llama(model, path=None, seqlen=2048):
    """
    Load a Llama causal LM in BF16.

    `model.seqlen` is intentionally capped by `seqlen` instead of blindly
    using Llama's (often much larger) max_position_embeddings, because the
    SparseGPT calibration buffers scale linearly with sequence length.
    """
    import torch

    def skip(*args, **kwargs):
        pass

    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip

    from transformers import AutoModelForCausalLM

    model_path = path if path is not None else model
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # Llama HF layout: model.embed_tokens / model.layers / model.norm.
    if (model.config.model_type != 'llama' or not hasattr(model, 'model')
            or not hasattr(model.model, 'layers')):
        raise TypeError(
            f"Unsupported model architecture: {model.__class__.__name__}. "
            "This script expects a Llama-style causal LM with model.layers."
        )

    max_pos = getattr(model.config, 'max_position_embeddings', seqlen)
    model.seqlen = min(int(seqlen), int(max_pos))
    return model


def _move_llama_input_modules(model, dev):
    """Move only modules needed before the first decoder layer to `dev`."""
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    # In newer Transformers, RoPE is computed once in LlamaModel before
    # entering the decoder layers, so its buffers must be on the same device.
    if hasattr(model.model, 'rotary_emb') and model.model.rotary_emb is not None:
        model.model.rotary_emb = model.model.rotary_emb.to(dev)


def _move_llama_input_modules_cpu(model):
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    if hasattr(model.model, 'rotary_emb') and model.model.rotary_emb is not None:
        model.model.rotary_emb = model.model.rotary_emb.cpu()


def _llama_layer_forward(layer, hidden_states, layer_kwargs):
    """Version-tolerant Llama decoder-layer forward used by pruning/eval."""
    out = layer(hidden_states, **layer_kwargs)
    if isinstance(out, tuple):
        return out[0]
    # Newer Transformers may return a ModelOutput-like object.
    if hasattr(out, 'last_hidden_state'):
        return out.last_hidden_state
    return out


@torch.no_grad()
def llama_sequential(model, dataloader, dev):
    from modelutils import find_layers
    from quant import Quantizer
    from sparsegpt import SparseGPT

    print('Starting Llama sequential pruning ...')

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    _move_llama_input_modules(model, dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size),
        dtype=dtype,
        device=dev,
    )
    cache = {'i': 0, 'layer_kwargs': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            # Newer Transformers LlamaModel reads this attribute from each
            # decoder layer before calling layer.forward().
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            if cache['i'] < args.nsamples:
                inps[cache['i']] = inp
                cache['i'] += 1
            # Preserve the exact kwargs prepared by LlamaModel. This is more
            # robust than manually constructing position_ids/cache_position/
            # position_embeddings across Transformers versions.
            cache['layer_kwargs'] = kwargs
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        if cache['i'] >= args.nsamples:
            break
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    if cache['i'] != args.nsamples:
        raise RuntimeError(
            f"Expected {args.nsamples} calibration samples, but captured {cache['i']}."
        )
    if cache['layer_kwargs'] is None:
        raise RuntimeError('Failed to capture Llama decoder-layer forward kwargs.')

    layers[0] = layers[0].cpu()
    _move_llama_input_modules_cpu(model)
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    layer_kwargs = cache['layer_kwargs']

    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i].to(dev)

        subset = find_layers(layer)
        print(f"subset = {subset}")
        gpts = {}
        for name in subset:
            if (not (args.minlayer <= i < args.maxlayer and args.prune_only in name)) == (not args.invert):
                continue
            gpts[name] = SparseGPT(subset[name])
            if args.wbits < 16:
                gpts[name].quantizer = Quantizer()
                gpts[name].quantizer.configure(
                    args.wbits, perchannel=True, sym=False, mse=False
                )

        def add_batch(name):
            def tmp(_, inp, out):
                # Llama Linear modules receive the activation tensor as inp[0].
                out_tensor = out[0] if isinstance(out, tuple) else out
                gpts[name].add_batch(inp[0].data, out_tensor.data)
            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            outs[j] = _llama_layer_forward(
                layer, inps[j].unsqueeze(0), layer_kwargs
            )

        for h in handles:
            h.remove()

        for name in gpts:
            print(i, name)
            print('Pruning ...')
            sparsity = args.sparsity
            gpts[name].fasterprune(
                sparsity,
                prunen=args.prunen,
                prunem=args.prunem,
                percdamp=args.percdamp,
                blocksize=args.blocksize,
            )
            gpts[name].free()

        for j in range(args.nsamples):
            outs[j] = _llama_layer_forward(
                layer, inps[j].unsqueeze(0), layer_kwargs
            )

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    model.config.use_cache = use_cache


@torch.no_grad()
def llama_eval(model, testenc, dev, dataset: str, log_wandb: bool = False):
    from modelutils import find_layers

    print('Evaluating Llama ...')

    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    _move_llama_input_modules(model, dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (nsamples, model.seqlen, model.config.hidden_size),
        dtype=dtype,
        device=dev,
    )
    cache = {'i': 0, 'layer_kwargs': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            # Newer Transformers LlamaModel reads this attribute from each
            # decoder layer before calling layer.forward().
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['layer_kwargs'] = kwargs
            raise ValueError

    layers[0] = Catcher(layers[0])
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module

    if cache['layer_kwargs'] is None:
        raise RuntimeError('Failed to capture Llama decoder-layer forward kwargs.')

    layers[0] = layers[0].cpu()
    _move_llama_input_modules_cpu(model)
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    layer_kwargs = cache['layer_kwargs']

    for i in range(len(layers)):
        print(i)
        layer = layers[i].to(dev)

        if args.gmp:
            subset = find_layers(layer)
            print(f"subset = {subset}")
            for name in subset:
                W = subset[name].weight.data
                thresh = torch.sort(torch.abs(W.flatten()))[0][int(W.numel() * args.sparsity)]
                W.data[torch.abs(W.data) <= thresh] = 0

        for j in range(nsamples):
            outs[j] = _llama_layer_forward(
                layer, inps[j].unsqueeze(0), layer_kwargs
            )

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    model.model.norm = model.model.norm.to(dev)
    model.lm_head = model.lm_head.to(dev)

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        hidden_states = model.model.norm(hidden_states)
        lm_logits = model.lm_head(hidden_states)

        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[
            :, (i * model.seqlen):((i + 1) * model.seqlen)
        ][:, 1:]

        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        )
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)

    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print(f"Perplexity: {ppl.item():3f}")
    if log_wandb:
        import wandb

        wandb.log({f'{dataset}/perplexity': ppl.item()})

    model.config.use_cache = use_cache



def find_archive_targets(model, folder):
    """Match each .npz archive to a named Linear in the Llama model."""
    folder = Path(folder)
    archives = sorted(path for path in folder.glob("*.npz") if path.is_file())
    if not archives:
        raise FileNotFoundError(f"No .npz archives in {folder.resolve()}")

    names = {}
    for name, module in model.named_modules():
        if name and isinstance(module, nn.Linear):
            for alias in {name, name.replace(".", "_")}:
                if alias in names and names[alias] != name:
                    raise ValueError(f"Ambiguous Linear archive alias: {alias}")
                names[alias] = name

    targets = {}
    unmatched = []
    for archive in archives:
        name = names.get(archive.stem)
        if name is None:
            unmatched.append(archive.name)
            continue
        if name in targets:
            raise ValueError(f"Multiple archives match {name}: {targets[name]} and {archive}")
        with np.load(archive, allow_pickle=False) as data:
            linear = model.get_submodule(name)
            expected = (linear.out_features, linear.in_features)
            shape = tuple(map(int, data["shape"]))
            if shape != expected:
                raise ValueError(f"{archive}: shape {shape} does not match {name} {expected}")
        targets[name] = archive

    if unmatched:
        print(f"Unmatched archives ({len(unmatched)}): {', '.join(unmatched)}", flush=True)
    if not targets:
        raise ValueError(f"No archive in {folder.resolve()} matched a Llama Linear")
    print(f"Matched {len(targets)} Linear modules from {len(archives)} archives", flush=True)
    return targets


def replace_archive_linears(model, targets, factory, label):
    """Replace only the Linear modules with matched archive names."""
    for name, archive in targets.items():
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        linear = getattr(parent, attribute)
        setattr(parent, attribute, factory(linear, archive))
    print(f"Replaced {len(targets)} Linear modules with {label}", flush=True)


@torch.no_grad()
def benchmark_model(model, input_ids, dev, warmup=10, iters=50, verbose_each_iter=True):
    """
    Warm up first, then time every measured iteration independently.

    Warmup iterations are NOT included in the statistics.
    Returns mean/std latency (ms), mean/std throughput (tokens/s),
    peak GPU memory (MB), and all per-iteration measurements.
    """
    if iters <= 0:
        raise ValueError("iters must be > 0")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    model.eval()
    model.config.use_cache = False

    model = model.to(dev)
    input_ids = input_ids.to(dev)

    batch_size = input_ids.shape[0]
    seq_len = input_ids.shape[1]
    tokens_per_iter = batch_size * seq_len

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    print(f"Warmup: {warmup} iterations (not included in statistics)")
    for _ in range(warmup):
        model(input_ids)
    torch.cuda.synchronize(dev)

    # Only measured iterations contribute to peak-memory statistics below.
    torch.cuda.reset_peak_memory_stats(dev)

    latencies_ms = []
    throughputs = []

    for iter_idx in range(1, iters + 1):
        # Make sure work from the previous iteration has completed before timing.
        torch.cuda.synchronize(dev)
        start = time.perf_counter()

        model(input_ids)

        # Include all CUDA work launched by this forward in this iteration's time.
        torch.cuda.synchronize(dev)
        end = time.perf_counter()

        latency_ms = (end - start) * 1000.0
        throughput = tokens_per_iter / ((end - start))

        latencies_ms.append(latency_ms)
        throughputs.append(throughput)

        if verbose_each_iter:
            print(
                f"Measured iter {iter_idx:03d}/{iters}: "
                f"latency={latency_ms:.3f} ms, "
                f"throughput={throughput:.2f} tokens/s"
            )

    latencies_ms = np.asarray(latencies_ms, dtype=np.float64)
    throughputs = np.asarray(throughputs, dtype=np.float64)

    latency_mean = float(np.mean(latencies_ms))
    latency_std = float(np.std(latencies_ms, ddof=1)) if iters > 1 else 0.0
    throughput_mean = float(np.mean(throughputs))
    throughput_std = float(np.std(throughputs, ddof=1)) if iters > 1 else 0.0
    peak_memory = torch.cuda.max_memory_allocated(dev) / 1024 / 1024

    print("\n===== Benchmark Statistics =====")
    print(f"Batch size: {batch_size}")
    print(f"Sequence length: {seq_len}")
    print(f"Warmup iterations: {warmup}")
    print(f"Measured iterations: {iters}")
    print(f"Latency mean: {latency_mean:.3f} ms/iter")
    print(f"Latency std : {latency_std:.3f} ms")
    print(f"Latency mean +/- std: {latency_mean:.3f} +/- {latency_std:.3f} ms")
    print(f"Throughput mean: {throughput_mean:.2f} tokens/s")
    print(f"Throughput std : {throughput_std:.2f} tokens/s")
    print(f"Peak memory: {peak_memory:.2f} MB")

    return {
        "latency_mean_ms": latency_mean,
        "latency_std_ms": latency_std,
        "throughput_mean_tokens_s": throughput_mean,
        "throughput_std_tokens_s": throughput_std,
        "peak_memory_mb": peak_memory,
        "latencies_ms": latencies_ms.tolist(),
        "throughputs_tokens_s": throughputs.tolist(),
    }



if __name__ == '__main__':
    import argparse
    import copy

    parser = argparse.ArgumentParser()

    parser.add_argument(
        'model', type=str,
        help='Llama model to load, e.g. `meta-llama/Llama-2-7b-hf`.'
    )
    parser.add_argument(
        'dataset', type=str, choices=['wikitext2', 'ptb', 'c4'],
        help='Where to extract calibration data from.'
    )
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--nsamples', type=int, default=128)
    parser.add_argument('--percdamp', type=float, default=.01)
    parser.add_argument('--sparsity', type=float, default=0)
    parser.add_argument('--prunen', type=int, default=0)
    parser.add_argument('--prunem', type=int, default=0)
    parser.add_argument('--blocksize', type=int, default=128)
    parser.add_argument('--gmp', action='store_true')
    parser.add_argument('--wbits', type=int, default=16)
    parser.add_argument('--minlayer', type=int, default=-1)
    parser.add_argument('--maxlayer', type=int, default=1000)
    parser.add_argument('--prune_only', type=str, default='')
    parser.add_argument('--invert', action='store_true')
    parser.add_argument('--save', type=str, default='')
    parser.add_argument('--log_wandb', action='store_true')

    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Run latency, throughput, and peak memory benchmark.'
    )
    parser.add_argument(
        '--eval_ppl',
        action='store_true',
        help='Run perplexity evaluation after layer replacement.'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=1,
        help='Batch size for benchmark input.'
    )
    parser.add_argument(
        '--seq_len',
        type=int,
        default=2048,
        help='Sequence length for benchmark input.'
    )
    parser.add_argument(
        '--model_seqlen',
        type=int,
        default=2048,
        help=(
            'Sequence length used by SparseGPT calibration and PPL evaluation. '
            'For Llama, keep 2048 for OPT-comparable experiments unless you intentionally need longer context.'
        )
    )
    parser.add_argument(
        '--warmup',
        type=int,
        default=10,
        help='Warmup iterations for benchmark.'
    )
    parser.add_argument(
        '--iters',
        type=int,
        default=50,
        help='Measured iterations for benchmark.'
    )
    parser.add_argument(
        '--compressed_folder',
        type=str,
        default='compressed/llama',
        help='Directory of version4 IASDC .npz weight archives.'
    )
    parser.add_argument(
        '--benchmark_target',
        type=str,
        default='all',
        choices=['cpu_offload', 'isdc', 'gpu', 'all'],
        help=(
            'Select which model to benchmark: cpu_offload, isdc, gpu, or all. '
            'Example: --benchmark_target cpu_offload'
        )
    )

    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check_decode_errors", action="store_true",
                        help="Synchronize and check the decoder error flag on each forward")
    print("llama_bfloat16_iasdc_fused")

    args = parser.parse_args()

    if args.log_wandb:
        import wandb

        wandb.init(config=args)

    DEV = torch.device(args.device)
    if DEV.type != "cuda" or not torch.cuda.is_available():
        parser.error("An available CUDA device is required")
    if DEV.index is None:
        DEV = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(DEV)
    model = get_llama(args.model, seqlen=args.model_seqlen).eval()
    print("model.dtype = ", model.dtype)

    if (args.sparsity or args.prunen) and not args.gmp:
        from datautils import get_loaders

        dataloader, _ = get_loaders(args.dataset, nsamples=args.nsamples,
                                    seed=args.seed, model=args.model, seqlen=model.seqlen)
        tick = time.time()
        llama_sequential(model, dataloader, DEV)

        for n, p in model.named_parameters():
            print(n, torch.mean((p == 0).float()))
            if 'down_proj' in n:
                break

        print("Pruning time:", time.time() - tick)

    # Build only the model variants that are actually needed.
    need_cpu_model = (
        args.eval_ppl
        or bool(args.save)
        or (args.benchmark and args.benchmark_target in ('cpu_offload', 'all'))
    )
    need_isdc_model = (
        args.eval_ppl
        or bool(args.save)
        or (args.benchmark and args.benchmark_target in ('isdc', 'all'))
    )
    need_layer_replacement = need_cpu_model or need_isdc_model

    model_original_cpu = copy.deepcopy(model) if need_cpu_model else None
    model_isdc = copy.deepcopy(model) if need_isdc_model else None

    if need_layer_replacement:
        targets = find_archive_targets(model, args.compressed_folder)

    if need_cpu_model:
        from originalCPULinear import replace_linear_layer_cpu

        replace_archive_linears(
            model_original_cpu, targets,
            lambda linear, _archive: replace_linear_layer_cpu(linear),
            "CPUOffloadLinear",
        )

    if need_isdc_model:
        from iasdc_linear import IASDCLinear

        replace_archive_linears(
            model_isdc, targets,
            lambda linear, archive: IASDCLinear.from_linear(
                linear, archive, device=DEV, check_errors=args.check_decode_errors
            ),
            "IASDCLinear",
        )

    if args.benchmark:
        print("\n===== Running Benchmark =====")
        print(f"Benchmark target: {args.benchmark_target}")

        vocab_size = model.config.vocab_size

        # Fix random seed to ensure reproducible input
        torch.manual_seed(0)
        input_ids = torch.randint(
            low=0,
            high=vocab_size,
            size=(args.batch_size, args.seq_len),
            dtype=torch.long
        )

        benchmark_targets = {
            'cpu_offload': (model_original_cpu, 'Original CPU-Offload'),
            'isdc': (model_isdc, 'Fused IASDC'),
            'gpu': (model, 'Original GPU'),
        }

        if args.benchmark_target == 'all':
            selected_targets = ['isdc', 'cpu_offload', 'gpu']
        else:
            selected_targets = [args.benchmark_target]

        benchmark_results = {}
        for target in selected_targets:
            model_instance, model_name = benchmark_targets[target]
            print(f"\n--- Benchmarking {model_name} ---")
            benchmark_results[target] = benchmark_model(
                model_instance,
                input_ids,
                DEV,
                warmup=args.warmup,
                iters=args.iters
            )
            if args.benchmark_target == "all":
                model_instance.cpu()
                gc.collect()
                torch.cuda.empty_cache()

    if args.eval_ppl:
        from datautils import get_loaders

        print("\n===== Running Perplexity Evaluation =====")

        for dataset in ['wikitext2', 'ptb', 'c4']:
            dataloader, testloader = get_loaders(
                dataset,
                seed=args.seed,
                model=args.model,
                seqlen=model.seqlen
            )

            print(f"\n--- Original CPU-Offload PPL: {dataset} ---")
            llama_eval(model_original_cpu, testloader, DEV, dataset, args.log_wandb)

            print(f"\n--- Fused IASDC PPL: {dataset} ---")
            llama_eval(model_isdc, testloader, DEV, dataset, args.log_wandb)

    if args.save:
        torch.save(model_original_cpu, args.save + "_original_cpu.pth")
        torch.save(model_isdc, args.save + "_isdc.pth")

    print("\nAll tests completed!")
