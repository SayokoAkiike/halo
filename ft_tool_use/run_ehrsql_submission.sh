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
validation_half=all
batch_size=32
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --early-stop-agreement) early_stop=true; shift ;;
    --structure-literal-gate) structure_literal_gate=true; shift ;;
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

source_commit='f9e1aa02160d39e3f8df52bf5c69c5cf2e472499'
source_root="https://raw.githubusercontent.com/glee4810/ehrsql-2024/${source_commit}/data/mimic_iv"
db_dir="$data_dir/data/mimic_iv"
mkdir -p "$db_dir/train" "$db_dir/valid" "$data_dir/scoring_program" "$out"

# Only the pinned, public demo database and train/validation files. No EHRSQL test split.
while read -r expected relative; do
  target="$db_dir/$relative"
  if [[ ! -f "$target" ]]; then
    temporary="${target}.part.$$"
    curl --fail --silent --show-error --location "${source_root}/${relative}" --output "$temporary"
    printf '%s  %s\n' "$expected" "$temporary" | sha256sum -c -
    mv "$temporary" "$target"
  fi
  printf '%s  %s\n' "$expected" "$target" | sha256sum -c -
done <<'SHA256'
a26a60261d7e3bbf1869ffd92efe1803abdbce3eb256a2883fc0439c63427796 mimic_iv.sqlite
8f6db5cd6a19ab1b343a9e46d073057877b841abae4f53a1e0c9b9d1021c826d tables.json
d6215562c03da5aa1cb096406eebefc15279847b7466b2604055dccd40d9e005 train/data.json
bbfc13a6291d8677eafe4c6b25f186708f5150abf8e19788fa567ec997855ca3 train/label.json
eeccae3bd8ec96b1bf5ae7a1cb0e723c971a015a17ab57467bf9b027a24c3e62 valid/data.json
9addafb996119b0e4a1b05928a6d4d42f33c073fa6d72edbdf8273faa40a6db0 valid/label.json
SHA256

cp "$repo"/ft_tool_use/ehrsql/scoring_program/*.py "$data_dir/scoring_program/"
cd "$repo"
args=(--model "$model" --ehrsql-dir "$data_dir" --out "$out" --mode e --samples 6 --seed "$seed" --validation-half "$validation_half" --batch-size "$batch_size")
if [[ -n "$adapter" ]]; then args+=(--adapter "$adapter"); fi
if [[ "$early_stop" == true ]]; then args+=(--early-stop-agreement); fi
if [[ "$structure_literal_gate" == true ]]; then args+=(--structure-literal-gate); fi
python -m ft_tool_use.run_ehrsql_eval "${args[@]}"
