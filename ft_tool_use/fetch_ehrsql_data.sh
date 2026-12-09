#!/usr/bin/env bash
# Fetches the pinned public EHRSQL 2024 demo database and train/validation files into DATA_DIR and checks their
# SHA-256. The test split is never fetched.
set -euo pipefail

[[ $# -eq 1 && "$1" == /* ]] || { printf 'Usage: bash ft_tool_use/fetch_ehrsql_data.sh ABS_DATA_DIR\n' >&2; exit 2; }
data_dir="$1"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source_commit='f9e1aa02160d39e3f8df52bf5c69c5cf2e472499'
source_root="https://raw.githubusercontent.com/glee4810/ehrsql-2024/${source_commit}/data/mimic_iv"
db_dir="$data_dir/data/mimic_iv"
mkdir -p "$db_dir/train" "$db_dir/valid" "$data_dir/scoring_program"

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
