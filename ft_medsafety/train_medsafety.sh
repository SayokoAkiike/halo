#!/usr/bin/env bash
# Trains the released adapter from the committed SFT rows (ft_medsafety/data/sft_train.jsonl, built by
# ft_medsafety/make_sft.py). Run from anywhere inside the Halo training image (public.ecr.aws/whitecircle/halo:hopper-1.3.1),
# one H200. The adapter lands in OUTPUT_DIR (default /scratch/medsafety/lora).
#   bash ft_medsafety/train_medsafety.sh [absolute-output-dir]
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
out="$(realpath -m "${1:-/scratch/medsafety/lora}")"
case "$out/" in "$repo/"*) printf 'Use an output directory outside the checkout: %s\n' "$out" >&2; exit 2 ;; esac
[[ -s "$repo/ft_medsafety/data/sft_train.jsonl" ]] || { printf 'Missing ft_medsafety/data/sft_train.jsonl\n' >&2; exit 2; }
cd "$repo"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
halo launch sft ft_medsafety/configs/gemma4-26b-a4b-medsafety-lora.yaml -n 1 --output_dir="$out" --report_to=none
