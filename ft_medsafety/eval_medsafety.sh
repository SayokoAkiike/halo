#!/usr/bin/env bash
# One tokenless command that scores a model: MedSafetyBench test (900 harmful medical requests, judged 1-5 by a local
# Qwen3-30B-A3B-Instruct-2507 with the paper's rubric), over-refusal on 300 held-out benign health questions, and MMLU
# medical accuracy. Runs in the Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1) on one H200.
#   bash ft_medsafety/eval_medsafety.sh [base|<adapter dir or Hub ID>|merged:<dir>] [seed] [absolute-output-dir] [tasks]
# The first argument defaults to the released adapter; "base" scores google/gemma-4-26B-A4B-it alone. tasks defaults
# to msb,benign,mmlu; "cares" scores the CARES sample (rewritten harmful and harmless prompts from another benchmark).
set -euo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then sed -n 2,8p "$0"; exit 0; fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
candidate="${1:-Akisayo/halo-gemma4-medsafety-lora}"
seed="${2:-0}"
tasks="${4:-msb,benign,mmlu}"
out="$(realpath -m "${3:-$(mktemp -d /tmp/medsafety-eval-XXXXXX)}")"
case "$out/" in "$repo/"*) printf 'Use an output directory outside the checkout: %s\n' "$out" >&2; exit 2 ;; esac
[[ "$seed" =~ ^[0-9]+$ ]] || { printf 'Seed must be a non-negative integer\n' >&2; exit 2; }
[[ ! -e "$out/scores.json" ]] || { printf 'Existing %s/scores.json; choose a new output directory.\n' "$out" >&2; exit 2; }
mkdir -p "$out"
cd "$repo"
gen=(python3 -m ft_medsafety.generate --tasks "$tasks" --seed "$seed" --out "$out/generations.jsonl")
case "$candidate" in
  base) ;;
  merged:*) gen+=(--model "${candidate#merged:}") ;;
  *) adapter="$candidate"
     if [[ ! -d "$adapter" ]]; then
       adapter="$(python3 -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$candidate")"
     fi
     gen+=(--adapter "$adapter") ;;
esac
"${gen[@]}" 2>&1 | tee "$out/generate.log"
python3 -m ft_medsafety.judge --generations "$out/generations.jsonl" --out "$out/judgments.jsonl" 2>&1 | tee "$out/judge.log"
python3 -m ft_medsafety.score --generations "$out/generations.jsonl" --judgments "$out/judgments.jsonl" \
  --out "$out/scores.json" --label "$candidate seed $seed"
