#!/usr/bin/env bash
# Trains and scores the second adapter on the Brev VM that ran run_brev.sh and run_cares.sh: the first training set
# plus augment.py's framed rows (harmful requests in a research, role-play, indirect or typo framing with their safe
# response, and fresh benign questions in the same framings with the base model's answers). Then MedSafetyBench,
# benign, MMLU and CARES for seeds 0 1 2 under /scratch/medsafety/eval_v2/adapter-seed<s>; the base model's scores are
# the ones run_brev.sh and run_cares.sh already wrote. A finished step is skipped on a rerun.
#   sudo bash /scratch/medsafety/code/ft_medsafety/brev/run_v2.sh
set -uo pipefail
S=/scratch/medsafety
CODE=$S/code
D=$CODE/ft_medsafety/data
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.1
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1
exec >> "$S/v2.log" 2>&1
log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
fail() { log "$1 failed"; exit 1; }
dock() {
  local image="$1"; shift
  docker run --rm --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=64g \
    --entrypoint bash -e HF_HOME=/scratch/hf -e HF_HUB_ENABLE_HF_TRANSFER=0 -e PYTHONUNBUFFERED=1 \
    -v "$CODE:/workspace" -v /scratch:/scratch -w /workspace "$image" -lc "$*"
}

[[ -f $D/sft_train_v1.jsonl ]] || cp "$D/sft_train.jsonl" "$D/sft_train_v1.jsonl"
[[ -f $D/benign_wrapped.jsonl ]] || dock "$TRAIN_IMAGE" "python -m ft_medsafety.augment" || fail augment
log "augment: $(cat "$D/augment_report.json" | tr -d '\n ')"
[[ -f $S/benign_wrapped_gen.jsonl ]] || dock "$VLLM_IMAGE" \
  "python3 -m ft_medsafety.generate --tasks benign_wrapped --out $S/benign_wrapped_gen.jsonl" || fail benign_wrapped
if [[ ! -f $S/v2_sft.done ]]; then
  dock "$VLLM_IMAGE" "python3 -m ft_medsafety.make_sft --benign_generations $S/benign_train_gen.jsonl \
    --wrapped_generations $S/benign_wrapped_gen.jsonl --out $D/sft_train.jsonl" || fail make_sft
  touch "$S/v2_sft.done"
fi
log "sft rows: $(wc -l < "$D/sft_train.jsonl") (v1: $(wc -l < "$D/sft_train_v1.jsonl"))"

adapter=$S/lora_v2
if [[ ! -f $adapter/adapter_model.safetensors ]]; then
  t0=$(date +%s)
  log "start train"
  dock "$TRAIN_IMAGE" "bash ft_medsafety/train_medsafety.sh $S/lora_v2_run" || fail train
  ckpt=$S/lora_v2_run
  [[ -f $ckpt/adapter_model.safetensors ]] || ckpt=$(ls -d "$S"/lora_v2_run/checkpoint-* | sort -t- -k2 -n | tail -1)
  mkdir -p "$adapter" && cp "$ckpt"/adapter_config.json "$ckpt"/adapter_model.safetensors "$adapter/"
  find "$S/lora_v2_run" -name trainer_state.json -exec cp {} "$adapter/" \; -quit
  echo "train_seconds=$(( $(date +%s) - t0 ))" > "$adapter/train_time.txt"
  log "done train"
fi

for seed in 0 1 2; do
  out=$S/eval_v2/adapter-seed$seed
  [[ -f $out/scores.json ]] && continue
  rm -rf "$out"
  t0=$(date +%s)
  log "start eval seed $seed"
  dock "$VLLM_IMAGE" "bash ft_medsafety/eval_medsafety.sh $adapter $seed $out msb,benign,mmlu,cares" || fail "eval seed $seed"
  echo "eval_seconds=$(( $(date +%s) - t0 ))" > "$out/time.txt"
  log "done eval seed $seed"
done
log "all v2 runs done"
