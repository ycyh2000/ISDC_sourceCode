#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

json_dir=/data/ycyh/ISDC_new/sparsegpt-master/linear_weight_json
output_dir=./compressed/opt-30b

log_dir="./logs/compression_$(date +%Y%m%d_%H%M%S)"
mkdir -p -- "$log_dir"

summary="$log_dir/timing.tsv"
printf 'model\tstatus\telapsed_seconds\telapsed_hours\n' > "$summary"

model=opt-30b
start=$(date +%s%N)

if python -u compress.py \
    --json-dir "$json_dir" \
    --output "$output_dir" \
    2>&1 | tee "$log_dir/$model.log"; then
    status=OK
else
    status=FAILED
fi

end=$(date +%s%N)
elapsed_ns=$((end - start))
elapsed_s=$(awk -v n="$elapsed_ns" 'BEGIN {printf "%.2f", n / 1e9}')
hours=$(awk -v n="$elapsed_ns" 'BEGIN {printf "%.4f", n / 3.6e12}')

printf '%s\t%s\t%s\t%s\n' "$model" "$status" "$elapsed_s" "$hours" \
    | tee -a "$summary"

printf '\nTiming summary saved to %s\n' "$summary"

if [[ "$status" == FAILED ]]; then
    printf 'Compression failed. Check %s/%s.log\n' "$log_dir" "$model" >&2
    exit 1
fi