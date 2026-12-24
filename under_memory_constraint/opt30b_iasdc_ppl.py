"""Evaluate OPT-30B IASDC perplexity using SparseGPT dataset loaders."""
import argparse
import importlib.util
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch
from torch.nn import functional as F
from iasdc_linear import DiskStaging
from datautils import get_loaders


def load_backend(path):
    spec = importlib.util.spec_from_file_location('opt_iasdc_backend', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot import {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def evaluate_ppl(model, staging, offloaded, testenc, device, args, dataset):
    ids = testenc if isinstance(testenc, torch.Tensor) else testenc.input_ids
    ids = ids.reshape(-1).cpu()
    nsamples = ids.numel() // args.seq_len
    if args.max_eval_samples is not None:
        nsamples = min(nsamples, args.max_eval_samples)
    if nsamples == 0:
        raise ValueError(f'{dataset}: not enough tokens for one complete sequence')
    total_nll = 0.0
    total_tokens = 0
    print(f'Dataset: {dataset}; samples: {nsamples}', flush=True)
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(nsamples):
        batch = ids[i * args.seq_len:(i + 1) * args.seq_len].unsqueeze(0).to(device)
        staging.begin(offloaded == 0)
        output = model(input_ids=batch, use_cache=False)
        torch.cuda.synchronize(device)
        staging.end()
        logits = output.logits
        # Chunk the vocabulary logits conversion to FP32 to limit temporary VRAM.
        for j in range(0, args.seq_len - 1, args.loss_chunk_tokens):
            end = min(j + args.loss_chunk_tokens, args.seq_len - 1)
            scores = logits[0, j:end, :].float()
            labels = batch[0, j + 1:end + 1]
            nll = F.cross_entropy(scores, labels, reduction='sum')
            total_nll += nll.item()
            total_tokens += labels.numel()
            del scores, labels, nll
        del logits, output, batch
        if (i + 1) % args.log_every == 0 or i + 1 == nsamples:
            print(f'[{dataset}] {i+1}/{nsamples}: PPL={math.exp(total_nll/total_tokens):.6f}', flush=True)
    result = dict(dataset=dataset, ppl=math.exp(total_nll/total_tokens), samples=nsamples,
                  predicted_tokens=total_tokens, mean_nll=total_nll/total_tokens,
                  elapsed_seconds=perf_counter()-start,
                  peak_memory_mib=torch.cuda.max_memory_allocated(device)/2**20)
    print(f'{dataset} Perplexity: {result["ppl"]:.6f}', flush=True)
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', type=Path, default=Path('opt30b_iasdc_inference.py'), help='Original IASDC inference script containing load_model')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--archives', type=Path, default=Path('compressed/opt-30b'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=1, help='Benchmark only; PPL uses one sequence per forward')
    p.add_argument('--seq-len', type=int, default=2048)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--iters', type=int, default=50)
    p.add_argument('--ram-cache-mib', type=int, default=0)
    p.add_argument('--offload-blocks', type=int)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--datasets', nargs='+', choices=['wikitext2','ptb','c4'], default=['wikitext2','ptb','c4'])
    p.add_argument('--mode', choices=['ppl','benchmark','both'], default='ppl')
    p.add_argument('--max-eval-samples', type=int)
    p.add_argument('--loss-chunk-tokens', type=int, default=128)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--output', type=Path, default=Path('opt30b_iasdc_ppl.json'))
    args = p.parse_args()
    if args.seq_len < 2 or min(args.batch_size,args.iters,args.loss_chunk_tokens,args.log_every)<1 or min(args.warmup,args.ram_cache_mib)<0 or (args.max_eval_samples is not None and args.max_eval_samples<1):
        p.error('Invalid benchmark or evaluation dimensions')
    if not args.backend.is_file():
        p.error(f'Original inference script not found: {args.backend}')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        p.error('A CUDA device is required')
    torch.cuda.set_device(device)
    device = torch.device('cuda',torch.cuda.current_device())
    backend = load_backend(args.backend)
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='opt-iasdc-npz') as executor:
        staging = DiskStaging(executor,args.ram_cache_mib*2**20)
        model, offloaded = backend.load_model(args,device,staging)
        model.eval()
        model.config.use_cache = False
        model.seqlen = args.seq_len
        def forward(ids,discover=False):
            staging.begin(discover or offloaded == 0)
            output = model(input_ids=ids,use_cache=False)
            torch.cuda.synchronize(device)
            staging.end()
            return output
        # Discover the scheduler order once, without scoring or timing.
        generator = torch.Generator().manual_seed(args.seed)
        ids = torch.randint(model.config.vocab_size,(args.batch_size if args.mode != 'ppl' else 1,args.seq_len),generator=generator).to(device)
        forward(ids,True)
        if args.mode in ('benchmark','both'):
            for _ in range(args.warmup):
                forward(ids)
            torch.cuda.reset_peak_memory_stats(device)
            elapsed=[]; h2d=set(); reads=set()
            for i in range(args.iters):
                start=perf_counter(); forward(ids); elapsed.append(perf_counter()-start)
                h2d.add(staging.h2d_bytes); reads.add(staging.npz_reads)
                print(f'Measured {i+1}/{args.iters}: {elapsed[-1]*1000:.3f} ms',flush=True)
            rate=[ids.numel()/t for t in elapsed]
            print(f'Latency mean: {mean(elapsed)*1000:.3f} ms')
            print(f'Latency std: {stdev(elapsed)*1000 if len(elapsed)>1 else 0:.3f} ms')
            print(f'Throughput mean: {mean(rate):.3f} tokens/s')
            print(f'Throughput std: {stdev(rate) if len(rate)>1 else 0:.3f} tokens/s')
            print(f'Peak memory: {torch.cuda.max_memory_allocated(device)/2**20:.2f} MiB')
            print(f'Weight H2D bytes/forward: {sorted(h2d)}')
            print(f'NPZ loads/forward: {sorted(reads)}')
        del ids
        if args.mode in ('ppl','both'):
            results=[]
            for dataset in args.datasets:
                trainloader,testloader=get_loaders(dataset,seed=args.seed,model=str(args.model),seqlen=args.seq_len)
                del trainloader
                results.append(evaluate_ppl(model,staging,offloaded,testloader,device,args,dataset))
                del testloader
                args.output.parent.mkdir(parents=True,exist_ok=True)
                args.output.write_text(json.dumps({'model':str(args.model),'archives':str(args.archives),'seq_len':args.seq_len,'seed':args.seed,'offload_blocks':args.offload_blocks,'ram_cache_mib':args.ram_cache_mib,'max_eval_samples':args.max_eval_samples,'results':results},indent=2),encoding='utf-8')
            print('\nPerplexity summary:')
            for r in results:
                print(f'{r["dataset"]:12s} {r["ppl"]:.6f}')
            print(f'Results saved to {args.output}')


if __name__ == '__main__':
    main()



# CUDA_VISIBLE_DEVICES=0 python -u opt30b_iasdc_ppl.py \
#   --backend opt30b_iasdc_inference.py \
#   --model /data/ycyh/models/opt-30b \
#   --archives /data/ycyh/ISDC_new/under_memory_constraint/compressed/opt-30b\
#   --offload-blocks  \
#   --ram-cache-mib 16384 \
#   --device cuda:0 \
#   --seq-len 2048 \
#   --seed 0 \
#   --datasets wikitext2 ptb c4 \
#   --mode ppl \
#   --output results/opt30b_iasdc_ppl.json \
#   2>&1 | tee opt30b_iasdc_ppl.log