#!/usr/bin/env bash
# Reproduces the released LoRA from public data: fetches EHRSQL 2024 train, builds the SFT rows with each null-answer
# row twice, and runs Halo SFT with ft_tool_use/configs/l_ehrsql_sft2null2.yaml. The adapter lands in SCRATCH_DIR/lora.
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  printf '%s\n' 'Usage: bash ft_tool_use/train_ehrsql_candidate.sh [absolute-scratch-dir]'
  exit 0
fi
[[ $# -le 1 ]] || { printf 'Too many arguments. See --help.\n' >&2; exit 2; }
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
scratch="$(realpath -m "${1:-$(mktemp -d /tmp/halo-ehrsql-train-XXXXXX)}")"
case "$scratch/" in "$repo/"*) printf 'Use a scratch directory outside the checkout: %s\n' "$scratch" >&2; exit 2 ;; esac
[[ ! -e "$scratch/lora" ]] || { printf 'Existing %s/lora; choose a new scratch directory.\n' "$scratch" >&2; exit 2; }

mkdir -p "$scratch"
bash "$repo/ft_tool_use/fetch_ehrsql_data.sh" "$scratch/ehrsql"
cd "$repo"
python -m ft_tool_use.make_ehrsql_sft --ehrsql-dir "$scratch/ehrsql" --out "$scratch/ehrsql_sft.jsonl" --null-repeat 2
sed -e "s#/outputs/e1/data/ehrsql_sft.jsonl#$scratch/ehrsql_sft.jsonl#" -e "s#/outputs/e1/lora#$scratch/lora#" \
  ft_tool_use/configs/l_ehrsql_sft2null2.yaml > "$scratch/sft.yaml"
halo launch sft "$scratch/sft.yaml"
