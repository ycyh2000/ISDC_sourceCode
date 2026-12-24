#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

weights_root=/data/ycyh/ISDC_new/ISDC_COMPRESSOR
log_dir="./logs/compression_$(date +%Y%m%d_%H%M%S)"
mkdir -p -- "$log_dir"

summary="$log_dir/timing.tsv"
printf 'model\tstatus\telapsed_seconds\telapsed_hours\n' > "$summary"

total_start=$SECONDS

for model in qwen7b mistral7b llama7b; do
    printf '\n===== Start %s =====\n' "$model"
    start=$SECONDS

    if python -u compress.py \
        --json-dir "$weights_root/${model}_4_8_bfloat16_weight" \
        --output "./compressed/$model" \
        2>&1 | tee "$log_dir/$model.log"; then
        status=OK
    else
        status=FAILED
    fi

    elapsed=$((SECONDS - start))
    hours=$(awk -v s="$elapsed" 'BEGIN {printf "%.4f", s / 3600}')
    printf '%s\t%s\t%s\t%s\n' "$model" "$status" "$elapsed" "$hours" \
        | tee -a "$summary"

    if [[ "$status" == FAILED ]]; then
        printf 'Compression failed. Check %s/%s.log\n' "$log_dir" "$model" >&2
        exit 1
    fi
done

total=$((SECONDS - total_start))
hours=$(awk -v s="$total" 'BEGIN {printf "%.4f", s / 3600}')
printf 'TOTAL\tOK\t%s\t%s\n' "$total" "$hours" | tee -a "$summary"
printf '\nTiming summary saved to %s\n' "$summary"








