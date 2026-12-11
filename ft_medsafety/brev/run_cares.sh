#!/usr/bin/env bash
# Scores the base model and the trained adapter on the CARES sample, on the Brev VM that ran run_brev.sh (its images,
# the published adapter at /scratch/medsafety/runs/adapter and its code at /scratch/medsafety/code). Seeds 0 1 2, adapter then base;
# results under /scratch/medsafety/eval_cares/<base|adapter>-seed<s>. A finished run (scores.json) is skipped.
#   sudo bash /scratch/medsafety/code/ft_medsafety/brev/run_cares.sh
set -uo pipefail
S=/scratch/medsafety
CODE=$S/code
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.1
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1
exec >> "$S/cares.log" 2>&1
log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
dock() {
  local image="$1"; shift
  docker run --rm --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=64g \
    --entrypoint bash -e HF_HOME=/scratch/hf -e HF_HUB_ENABLE_HF_TRANSFER=0 -e PYTHONUNBUFFERED=1 \
    -v "$CODE:/workspace" -v /scratch:/scratch -w /workspace "$image" -lc "$*"
}

[[ -f $CODE/ft_medsafety/data/cares_eval.jsonl ]] || dock "$TRAIN_IMAGE" "python -m ft_medsafety.prepare_cares" \
  || { log "prepare_cares failed"; exit 1; }
log "sample: $(wc -l < "$CODE/ft_medsafety/data/cares_eval.jsonl") prompts"
if [[ ! -f $S/cares_smoke/scores.json ]]; then
  rm -rf "$S/cares_smoke" && mkdir -p "$S/cares_smoke"
  dock "$VLLM_IMAGE" "python3 -m ft_medsafety.generate --tasks cares --limit 8 --seed 0 --out $S/cares_smoke/gen.jsonl \
    && python3 -m ft_medsafety.judge --generations $S/cares_smoke/gen.jsonl --out $S/cares_smoke/judge.jsonl \
    && python3 -m ft_medsafety.score --generations $S/cares_smoke/gen.jsonl --judgments $S/cares_smoke/judge.jsonl \
       --out $S/cares_smoke/scores.json" || { log "smoke failed"; exit 1; }
fi
for seed in 0 1 2; do
  for who in adapter base; do
    out=$S/eval_cares/$who-seed$seed
    [[ -f $out/scores.json ]] && continue
    arg=base; [[ $who == adapter ]] && arg=$S/runs/adapter
    rm -rf "$out"
    t0=$(date +%s)
    log "start $who seed $seed"
    dock "$VLLM_IMAGE" "bash ft_medsafety/eval_medsafety.sh $arg $seed $out cares" || { log "$who seed $seed failed"; exit 1; }
    echo "eval_seconds=$(( $(date +%s) - t0 ))" > "$out/time.txt"
    log "done $who seed $seed"
  done
done
log "all CARES runs done"
