#!/usr/bin/env bash
set -u
set -o pipefail

cd "$(dirname "$0")" || exit 1

model=/data/ycyh/ISDC_new/models/opt-30b
archives=./compressed/opt-30b
log_dir=${1:?Pass a run directory under pinned_offloadall_log}
summary="$log_dir/summary.tsv"

printf 'method\toffload_blocks\tbatch_size\tpython_exit_code\ttee_exit_code\tlog\n' \
    > "$summary" || exit 1

failed=0

for method in cpu iasdc; do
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
        log="$log_dir/opt30b_${method}_pinned_offload48_bs${batch}_seq128_10w_50i.log"
        printf '\n===== %s | batch=%s | offload=48 =====\n' "$method" "$batch"

        CUDA_VISIBLE_DEVICES=5 python -X faulthandler -u "$script" \
            --model "$model" \
            --archives "$archives" \
            --offload-blocks 48 --ram-cache-mib "$ram_cache_mib" --pin-memory \
            --device cuda:0 --batch-size "$batch" --seq-len 128 \
            --warmup 10 --iters 50 2>&1 | tee "$log"

        status=("${PIPESTATUS[@]}")
        printf '%s\t48\t%s\t%s\t%s\t%s\n' \
            "$method" "$batch" "${status[0]}" "${status[1]}" "$log" \
            >> "$summary" || exit 1

        if (( status[0] != 0 || status[1] != 0 )); then
            failed=1
            printf 'Failed (Python=%s, tee=%s). See %s\n' \
                "${status[0]}" "${status[1]}" "$log" >&2
        fi
    done
done

printf '\nSweep finished. Summary: %s\n' "$summary"
exit "$failed"
