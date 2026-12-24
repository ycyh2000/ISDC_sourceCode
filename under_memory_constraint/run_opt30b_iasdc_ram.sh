#!/usr/bin/env bash
set -eo pipefail

cd /data/ycyh/ISDC_new/under_memory_constraint
source /data/ycyh/anaconda3/etc/profile.d/conda.sh
conda activate ISDC-opt30b

seq_len=128
log_dir="./logs/opt30b_iasdc_ram_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$log_dir"

for batch in 1 2 4 8; do
  log="$log_dir/opt30b_iasdc_ram_bs${batch}_seq${seq_len}_10w_50i.log"
  printf '\n===== Starting batch size %s =====\nLog: %s\n' "$batch" "$log"

  if CUDA_VISIBLE_DEVICES=5 python -X faulthandler -u opt30b_iasdc_inference.py \
      --model /data/ycyh/ISDC_new/models/opt-30b \
      --archives /data/ycyh/ISDC_new/under_memory_constraint/compressed/opt-30b \
      --ram-cache-mib 49152 \
      --device cuda:0 --batch-size "$batch" --seq-len "$seq_len" \
      --warmup 10 --iters 50 2>&1 | tee "$log"; then
    printf '===== Finished batch size %s =====\n' "$batch"
  else
    printf 'Batch size %s failed. Check %s\n' "$batch" "$log" >&2
    exit 1
  fi
done