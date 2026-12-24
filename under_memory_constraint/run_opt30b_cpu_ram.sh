#!/usr/bin/env bash
set -eo pipefail

cd /data/ycyh/ISDC_new/under_memory_constraint
source /data/ycyh/anaconda3/etc/profile.d/conda.sh
conda activate ISDC-opt30b

log_dir="./logs/opt30b_cpu_ram_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$log_dir"

for batch in 1 2 4 8; do
  log="$log_dir/opt30b_cpu_ram_bs${batch}_seq128_10w_50i.log"
  printf '\n===== Starting batch size %s =====\nLog: %s\n' "$batch" "$log"

  CUDA_VISIBLE_DEVICES=5 python -X faulthandler -u opt30b_cpu_inference.py \
    --model /data/ycyh/ISDC_new/models/opt-30b \
    --archives ./compressed/opt-30b \
    --ram-cache-mib 65536 \
    --device cuda:0 --batch-size "$batch" --seq-len 128 \
    --warmup 10 --iters 50 2>&1 | tee "$log"

  printf '===== Finished batch size %s =====\n' "$batch"
done