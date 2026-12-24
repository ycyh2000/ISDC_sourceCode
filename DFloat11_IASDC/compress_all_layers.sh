#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

if (( $# != 2 )); then
    echo "Usage: bash compress_all_layers.sh <json_dir> <output_dir>" >&2
    exit 1
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
weight_dir="$1"
output_dir="$2"

files=("$weight_dir"/*.json)
if (( ${#files[@]} == 0 )); then
    echo "No JSON files found in $weight_dir" >&2
    exit 1
fi

mkdir -p -- "$output_dir"

index=0
for file in "${files[@]}"; do
    index=$((index + 1))
    filename="${file##*/}"
    layer="${filename%.json}"

    printf '\n[%d/%d] Compressing %s\n' "$index" "${#files[@]}" "$filename"

    python -u "$script_dir/compress.py" \
        --matrix "$file" \
        --layout compact \
        --output "$output_dir/$layer.npz"
done

printf '\nCompressed %d weight matrices into %s\n' "${#files[@]}" "$output_dir"