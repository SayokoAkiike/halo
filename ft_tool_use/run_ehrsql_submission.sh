#!/usr/bin/env bash
# Draft clean-checkout evaluation entry point. Copy to ft_tool_use/ in the
# candidate branch and verify inside the Halo H200 image before submission.
set -euo pipefail

usage() {
  printf '%s\n' 'Usage: bash ft_tool_use/run_ehrsql_submission.sh --model HUB_ID --seed N --out ABS_DIR [--adapter HUB_ID_OR_PATH] [--data-dir ABS_DIR] [--early-stop-agreement] [--validation-half all|b] [--batch-size N]'
}

model=''
adapter=''
seed=''
out=''
data_dir=''
early_stop=false
structure_literal_gate=false
event_direction_gate=false
value_grounding_gate=false
visualization_request_gate=false
validation_half=all
batch_size=32
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --early-stop-agreement) early_stop=true; shift ;;
    --structure-literal-gate) structure_literal_gate=true; shift ;;
    --event-direction-gate) event_direction_gate=true; shift ;;
    --value-grounding-gate) value_grounding_gate=true; shift ;;
    --visualization-request-gate) visualization_request_gate=true; shift ;;
    --model|--adapter|--seed|--out|--data-dir|--validation-half|--batch-size)
      (($# >= 2)) || { usage >&2; exit 2; }
      key="$1"
      value="$2"
      shift 2
      case "$key" in
        --model) model="$value" ;;
        --adapter) adapter="$value" ;;
        --seed) seed="$value" ;;
        --out) out="$value" ;;
        --data-dir) data_dir="$value" ;;
        --validation-half) validation_half="$value" ;;
        --batch-size) batch_size="$value" ;;
      esac ;;
    *) usage >&2; exit 2 ;;
  esac
done

[[ -n "$model" && "$seed" =~ ^[0-9]+$ && "$out" == /* ]] || { usage >&2; exit 2; }
[[ "$validation_half" == all || "$validation_half" == b ]] || { usage >&2; exit 2; }
[[ "$validation_half" != b || "$early_stop" == true ]] || { printf 'B-only requires --early-stop-agreement.\n' >&2; exit 2; }
[[ "$structure_literal_gate" == false || "$early_stop" == true ]] || { usage >&2; exit 2; }
[[ "$batch_size" =~ ^[1-9][0-9]*$ ]] || { usage >&2; exit 2; }
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
out="$(realpath -m "$out")"
data_dir="$(realpath -m "${data_dir:-${out}/ehrsql}")"
for target in "$out" "$data_dir"; do
  case "$target/" in "$repo/"*) printf 'Use a scratch directory outside the checkout: %s\n' "$target" >&2; exit 2 ;; esac
done
[[ ! -e "$out/scores.json" ]] || { printf 'Existing scores.json; choose a new output directory.\n' >&2; exit 2; }

bash "$repo/ft_tool_use/fetch_ehrsql_data.sh" "$data_dir"
mkdir -p "$out"
cd "$repo"
args=(--model "$model" --ehrsql-dir "$data_dir" --out "$out" --mode e --samples 6 --seed "$seed" --validation-half "$validation_half" --batch-size "$batch_size")
if [[ -n "$adapter" ]]; then args+=(--adapter "$adapter"); fi
if [[ "$early_stop" == true ]]; then args+=(--early-stop-agreement); fi
if [[ "$structure_literal_gate" == true ]]; then args+=(--structure-literal-gate); fi
if [[ "$event_direction_gate" == true ]]; then args+=(--event-direction-gate); fi
if [[ "$value_grounding_gate" == true ]]; then args+=(--value-grounding-gate); fi
if [[ "$visualization_request_gate" == true ]]; then args+=(--visualization-request-gate); fi
python -m ft_tool_use.run_ehrsql_eval "${args[@]}"
