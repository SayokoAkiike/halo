#!/usr/bin/env bash
# One tokenless model-scoring command. The default adapter ID is the proposed
# release name and must be public before the final submission is made.
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  printf '%s\n' 'Usage: bash ft_tool_use/eval_ehrsql_candidate.sh [base-or-adapter-Hub-ID] [sampling-seed] [absolute-output-dir]'
  exit 0
fi
[[ $# -le 3 ]] || { printf 'Too many arguments. See --help.\n' >&2; exit 2; }
base='Qwen/Qwen3-4B-Instruct-2507'
candidate="${1:-Akisayo/halo-ehrsql-null2-lora}"
seed="${2:-0}"
out="${3:-$(mktemp -d /tmp/halo-ehrsql-XXXXXX)}"
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
args=(--model "$base" --seed "$seed" --out "$out" --early-stop-agreement --structure-literal-gate --event-direction-gate --value-grounding-gate --visualization-request-gate --validation-half all)
if [[ "$candidate" != "$base" ]]; then args+=(--adapter "$candidate"); fi
bash "$dir/run_ehrsql_submission.sh" "${args[@]}"
