#!/usr/bin/env bash
set -u
set -o pipefail

cd "$(dirname "$0")" || exit 1

model=/data/ycyh/ISDC_new/models/opt-30b
archives=./compressed/opt-30b
log_dir=${1:?Pass a run directory under pinned_logs}
mkdir -p "$log_dir" || exit 1

summary="$log_dir/summary.tsv"
printf 'method\toffload_blocks\tbatch_size\tpython_exit_code\ttee_exit_code\tlog\n' > "$summary"

for method in iasdc; do
    case "$method" in
        cpu)
            script=opt30b_cpu_inference_pinned.py
            ram_cache_mib=65536
            ;;
        iasdc)
            script=opt30b_iasdc_inference_pinned.py
            ram_cache_mib=49152
            ;;
    esac

    for batch in 1 2 4 8; do
        for blocks in {0..9}; do
            log="$log_dir/opt30b_${method}_pinned_offload${blocks}_bs${batch}_seq128_10w_50i.log"
            printf '\n===== %s | batch=%s | offload=%s =====\n' "$method" "$batch" "$blocks"

            CUDA_VISIBLE_DEVICES=5 python -X faulthandler -u "$script" \
                --model "$model" --archives "$archives" \
                --pin-memory --ram-cache-mib "$ram_cache_mib" \
                --offload-blocks "$blocks" \
                --device cuda:0 --batch-size "$batch" --seq-len 128 \
                --warmup 10 --iters 50 2>&1 | tee "$log"

            status=("${PIPESTATUS[@]}")
            printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$method" "$blocks" "$batch" "${status[0]}" "${status[1]}" "$log" >> "$summary"

            if (( status[0] != 0 || status[1] != 0 )); then
                printf 'Failed (Python=%s, tee=%s). See %s\n' \
                    "${status[0]}" "${status[1]}" "$log" >&2
            fi
        done
    done
done

printf '\nSweep finished. Summary: %s\n' "$summary"
