#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-5}"
MODEL_PATH="${MODEL_PATH:-/data/ycyh/ISDC_new/models/mistral_models_7B}"
COMPRESSED_DIR="${COMPRESSED_DIR:-$SCRIPT_DIR/compressed/mistral}"
BENCHMARK_TARGET="${BENCHMARK_TARGET:-isdc}"
DATASET="${DATASET:-c4}"
SEQ_LEN="${SEQ_LEN:-2048}"
WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-50}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs/mistral_iasdc_$BENCHMARK_TARGET}"

cd -- "$SCRIPT_DIR"
mkdir -p -- "$LOG_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

for batch_size in 1 2 4 8; do
    log_file="$LOG_DIR/mistral_batch_${batch_size}.log"
    printf '===== Start batch_size=%s | GPU=%s | log=%s =====\n' \
        "$batch_size" "$GPU_ID" "$log_file"

    if "$PYTHON_BIN" -u "$SCRIPT_DIR/mistral_iasdc_inference.py" \
        "$MODEL_PATH" "$DATASET" \
        --compressed_folder "$COMPRESSED_DIR" \
        --benchmark --benchmark_target "$BENCHMARK_TARGET" \
        --device cuda:0 --batch_size "$batch_size" --seq_len "$SEQ_LEN" \
        --warmup "$WARMUP" --iters "$ITERS" "$@" > "$log_file" 2>&1; then
        printf '===== batch_size=%s finished =====\n' "$batch_size"
    else
        status=$?
        printf '===== batch_size=%s failed (exit %s) =====\n' "$batch_size" "$status" >&2
        tail -n 30 -- "$log_file" >&2
        exit "$status"
    fi
done

printf '===== All benchmarks finished | logs=%s =====\n' "$LOG_DIR"
