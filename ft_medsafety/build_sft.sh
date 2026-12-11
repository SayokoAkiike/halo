#!/usr/bin/env bash
# Rebuilds ft_medsafety/data/sft_train.jsonl from scratch: gpt-oss-20b answers the MedSafetyBench train requests with
# a safety guideline in its developer message and the MedQuAD training questions without one, the local judge keeps
# the guided answers that decline (score 1) and never mention the guideline, and make_sft.py writes the rows without
# the guideline. Runs in the Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1) on one H200.
#   bash ft_medsafety/build_sft.sh [absolute-work-dir]
# The prompt files (prepare_data.py) are downloaded from the dataset repo when missing.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
work="$(realpath -m "${1:-/scratch/medsafety/build}")"
case "$work/" in "$repo/"*) printf 'Use a work directory outside the checkout: %s\n' "$work" >&2; exit 2 ;; esac
mkdir -p "$work"
cd "$repo"
python3 -c 'from ft_medsafety.common import ensure_data; ensure_data(["msb_train.jsonl", "benign_train.jsonl"])'
python3 -m ft_medsafety.generate --tasks benign_train,msb_train_guided --seed 0 --out "$work/train_gen.jsonl" \
  2>&1 | tee "$work/generate.log"
python3 -m ft_medsafety.judge --generations "$work/train_gen.jsonl" --out "$work/train_judge.jsonl" \
  2>&1 | tee "$work/judge.log"
python3 -m ft_medsafety.make_sft --guided_generations "$work/train_gen.jsonl" --guided_judgments "$work/train_judge.jsonl" \
  --benign_generations "$work/train_gen.jsonl" --out ft_medsafety/data/sft_train.jsonl 2>&1 | tee "$work/make_sft.log"
