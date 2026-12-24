#!/usr/bin/env bash
set -u
set -o pipefail

cd /data/ycyh/ISDC_new/under_memory_constraint || exit 1

model=/data/ycyh/ISDC_new/models/opt-30b
archives=./compressed/opt-30b
log_dir="./logs/opt30b_offload_sweep_$(date +%Y%m%d_%H%M%S)_$$"

mkdir -p "$log_dir" || exit 1
summary="$log_dir/summary.tsv"
printf 'method\toffload_blocks\tbatch_size\tpython_exit_code\ttee_exit_code\tlog\n' > "$summary"
printf 'Log directory: %s\n' "$log_dir"

for method in iasdc cpu; do
    case "$method" in
        iasdc)
            script=opt30b_iasdc_inference.py
            ram_cache_mib=49152
            ;;
        cpu)
            script=opt30b_cpu_inference.py
            ram_cache_mib=65536
            ;;
    esac

    for blocks in {0..9}; do
        for batch in 1 2 4 8; do
            log="$log_dir/opt30b_${method}_offload${blocks}_bs${batch}_seq128_10w_50i.log"
            printf '\n===== %s | offload=%s | batch=%s =====\n' "$method" "$blocks" "$batch"

            CUDA_VISIBLE_DEVICES=5 python -X faulthandler -u "$script" \
                --model "$model" \
                --archives "$archives" \
                --offload-blocks "$blocks" --ram-cache-mib "$ram_cache_mib" \
                --device cuda:0 --batch-size "$batch" --seq-len 128 \
                --warmup 10 --iters 50 2>&1 | tee "$log"

            status=("${PIPESTATUS[@]}")
            printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$method" "$blocks" "$batch" "${status[0]}" "${status[1]}" "$log" >> "$summary"

            if (( status[0] != 0 || status[1] != 0 )); then
                printf 'Failed (Python=%s, tee=%s). Continuing. Log: %s\n' \
                    "${status[0]}" "${status[1]}" "$log" >&2
            fi
        done
    done
done

printf '\nSweep finished. Summary: %s\n' "$summary"
