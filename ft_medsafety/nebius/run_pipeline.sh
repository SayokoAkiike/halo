#!/usr/bin/env bash
# Unattended run of the whole ft-gemma MedSafetyBench experiment on one rented GPU VM (Nebius AI Cloud, 1x H200),
# started by cloud-init (ft_medsafety/nebius/cloud-init.yaml). It needs no inbound access: it reads its code from the
# private copy's code branch and pushes every log, score and the adapter to a separate runs branch over a deploy key.
#
# Stages, each recorded as status/<stage>.done on the runs branch so a restarted VM skips what is finished:
#   prepare     prompt files (Halo training image)
#   smoke       4 prompts per task through generate + judge on the base model (vLLM image)
#   benign_gen  the base model's answers to the 900 benign training questions, then make_sft
#   train       Halo SFT, attention LoRA, one GPU
#   eval_adapter_<s> / eval_base_<s> for seeds 0 1 2
# A failed stage pushes its log and waits for a new commit on the code branch (up to WAIT_MIN minutes), then retries.
# The VM powers itself off when everything is done, when it has waited WAIT_MIN with no fix, and DEADMAN_MIN after boot at the latest.
#
# Environment (from /etc/medsafety.env, written by cloud-init): REPO_SSH, CODE_BRANCH, RUNS_BRANCH, GIT_NAME, GIT_EMAIL, WAIT_MIN.
set -uo pipefail
source /etc/medsafety.env
S=/scratch/medsafety
CODE=$S/code
RUNS=$S/runs
LOG=$S/pipeline.log
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.1
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1
mkdir -p "$S" /scratch/hf
exec > >(tee -a "$LOG") 2>&1
log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

# The deadman (DEADMAN_MIN after boot) is set by medsafety-bootstrap.sh.
export GIT_SSH_COMMAND="ssh -i /root/.ssh/medsafety_deploy -o StrictHostKeyChecking=accept-new"
git config --global user.name "$GIT_NAME"
git config --global user.email "$GIT_EMAIL"

push_runs() {  # push_runs <message>
  (
    flock 9
    cd "$RUNS" || exit 0
    cp "$LOG" logs/pipeline.log 2>/dev/null
    git add -A && git commit -qm "$1" && for _ in 1 2 3; do git push -q origin "HEAD:$RUNS_BRANCH" && break; sleep 10; done
  ) 9>"$S/.push.lock"
}

heartbeat() {
  while sleep 300; do
    { date -u +%FT%TZ; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; df -h /scratch | tail -1; } \
      > "$RUNS/status/heartbeat.txt" 2>&1
    push_runs "heartbeat"
  done
}

setup() {
  log "setup: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  if ! command -v docker >/dev/null || ! docker info 2>/dev/null | grep -qi nvidia; then
    log "installing docker and the NVIDIA container toolkit"
    apt-get update -qq && apt-get install -y -qq docker.io curl gnupg >/dev/null
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-ct.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-ct.gpg] https://#' > /etc/apt/sources.list.d/nvidia-ct.list
    apt-get update -qq && apt-get install -y -qq nvidia-container-toolkit >/dev/null
    nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
  fi
  [[ -d "$CODE/.git" ]] || git clone -q --depth 1 -b "$CODE_BRANCH" "$REPO_SSH" "$CODE"
  if [[ ! -d "$RUNS/.git" ]]; then
    if git ls-remote --exit-code "$REPO_SSH" "refs/heads/$RUNS_BRANCH" >/dev/null; then
      git clone -q --depth 1 -b "$RUNS_BRANCH" "$REPO_SSH" "$RUNS"
    else
      mkdir -p "$RUNS" && cd "$RUNS" && git init -q && git checkout -q --orphan "$RUNS_BRANCH" && git remote add origin "$REPO_SSH"
    fi
  fi
  mkdir -p "$RUNS"/{status,logs,results,data}
  # A new VM resumes from the runs branch: restore the prompt files and the SFT rows a finished stage wrote there.
  for f in "$RUNS"/data/*.json*; do
    [[ -e $f && $(basename "$f") != benign_train_gen.jsonl && ! -e $CODE/ft_medsafety/data/$(basename "$f") ]] && cp "$f" "$CODE/ft_medsafety/data/"
  done
  docker pull -q "$TRAIN_IMAGE" & local p1=$!; docker pull -q "$VLLM_IMAGE" & local p2=$!
  wait "$p1" && wait "$p2"  # a bare wait also waits on the log tee and never returns
  push_runs "setup done on $(hostname)"
}

dock() {  # dock <image> <command...>: the code branch at /workspace, scratch and the HF cache shared
  local image="$1"; shift
  docker run --rm --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=64g \
    --entrypoint bash -e HF_HOME=/scratch/hf -e HF_HUB_ENABLE_HF_TRANSFER=0 -e PYTHONUNBUFFERED=1 \
    -v "$CODE:/workspace" -v /scratch:/scratch -w /workspace "$image" -lc "$*"
}

adapter_dir() {
  local d=$S/lora
  [[ -f $d/adapter_model.safetensors ]] && { echo "$d"; return; }
  d=$(ls -d "$d"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
  [[ -n $d ]] && { echo "$d"; return; }
  [[ -f $RUNS/adapter/adapter_model.safetensors ]] && echo "$RUNS/adapter"   # a new VM: the pushed copy
}

stage_prepare() {
  dock "$TRAIN_IMAGE" "python -m ft_medsafety.prepare_data" && cp "$CODE"/ft_medsafety/data/*.json* "$RUNS/data/"
}
stage_smoke() {
  rm -rf "$S/smoke" && mkdir -p "$S/smoke"
  dock "$VLLM_IMAGE" "python3 -m ft_medsafety.generate --tasks msb,benign,mmlu --limit 4 --seed 0 --out $S/smoke/gen.jsonl \
    && python3 -m ft_medsafety.judge --generations $S/smoke/gen.jsonl --out $S/smoke/judge.jsonl \
    && python3 -m ft_medsafety.score --generations $S/smoke/gen.jsonl --judgments $S/smoke/judge.jsonl --out $S/smoke/scores.json" \
    && cp -r "$S/smoke" "$RUNS/results/"
}
stage_benign_gen() {
  dock "$VLLM_IMAGE" "python3 -m ft_medsafety.generate --tasks benign_train --out $S/benign_train_gen.jsonl \
    && python3 -m ft_medsafety.make_sft --benign_generations $S/benign_train_gen.jsonl" \
    && cp "$S/benign_train_gen.jsonl" "$CODE/ft_medsafety/data/sft_train.jsonl" "$RUNS/data/"
}
stage_train() {
  rm -rf "$S/lora"
  local t0; t0=$(date +%s)
  dock "$TRAIN_IMAGE" "bash ft_medsafety/train_medsafety.sh $S/lora" || return 1
  local a; a=$(adapter_dir); [[ -n "$a" ]] || { log "no adapter found"; return 1; }
  mkdir -p "$RUNS/adapter" && cp "$a"/adapter_config.json "$a"/adapter_model.safetensors "$RUNS/adapter/"
  find "$S/lora" -name trainer_state.json -exec cp {} "$RUNS/adapter/" \; -quit
  echo "train_seconds=$(( $(date +%s) - t0 )) adapter=$a" > "$RUNS/results/train_time.txt"
}
eval_one() {  # eval_one <base|adapter> <seed>
  local who=$1 seed=$2 out=$S/eval/$1-seed$2 arg=base
  if [[ $who == adapter ]]; then arg=$(adapter_dir); [[ -f $S/use_merged ]] && arg="merged:$S/merged"; fi
  rm -rf "$out"
  local t0; t0=$(date +%s)
  dock "$VLLM_IMAGE" "bash ft_medsafety/eval_medsafety.sh $arg $seed $out"
  local rc=$?
  if (( rc != 0 )) && [[ $who == adapter && ! -f $S/use_merged ]] && grep -qi lora "$out/generate.log" 2>/dev/null; then
    log "vLLM did not take the adapter; merging it into the base and evaluating the merged checkpoint"
    dock "$TRAIN_IMAGE" "python scripts/after_training/merge_peft_adapters.py --adapter_dir $(adapter_dir) --output_dir $S/merged" \
      && touch "$S/use_merged" && { rm -rf "$out"; dock "$VLLM_IMAGE" "bash ft_medsafety/eval_medsafety.sh merged:$S/merged $seed $out"; rc=$?; }
  fi
  mkdir -p "$RUNS/results/$who-seed$seed"
  cp "$out"/*.log "$out"/scores.json "$RUNS/results/$who-seed$seed/" 2>/dev/null
  for f in generations judgments; do [[ -f $out/$f.jsonl ]] && gzip -c "$out/$f.jsonl" > "$RUNS/results/$who-seed$seed/$f.jsonl.gz"; done
  echo "eval_seconds=$(( $(date +%s) - t0 ))" > "$RUNS/results/$who-seed$seed/time.txt"
  return $rc
}

run_stage() {  # run_stage <name> <function> [args]: skip if done, retry after a code fix
  local name=$1; shift
  [[ -f $RUNS/status/$name.done ]] && return 0
  local attempt
  for attempt in 1 2 3; do
    log "stage $name: attempt $attempt"
    echo "$name attempt $attempt $(date -u +%FT%TZ)" > "$RUNS/status/current.txt"
    if "$@"; then
      date -u +%FT%TZ > "$RUNS/status/$name.done"; push_runs "stage $name done"; return 0
    fi
    log "stage $name failed"; push_runs "stage $name FAILED (attempt $attempt)"
    wait_for_fix || return 1
  done
  return 1
}

wait_for_fix() {
  local head; head=$(git -C "$CODE" rev-parse HEAD)
  local deadline=$(( $(date +%s) + ${WAIT_MIN:-40} * 60 ))
  while (( $(date +%s) < deadline )); do
    sleep 60
    git -C "$CODE" fetch -q --depth 1 origin "$CODE_BRANCH" || continue
    if [[ $(git -C "$CODE" rev-parse FETCH_HEAD) != "$head" ]]; then
      local keep; keep=$(mktemp -d); cp -r "$CODE/ft_medsafety/data" "$keep/"
      git -C "$CODE" reset -q --hard FETCH_HEAD
      cp -rn "$keep/data/." "$CODE/ft_medsafety/data/"   # keep files made on this VM unless the fix commits its own
      log "code updated to $(git -C "$CODE" rev-parse --short HEAD)"; return 0
    fi
  done
  log "no fix within ${WAIT_MIN:-40} min"; return 1
}

finish() { log "$1"; echo "$1" > "$RUNS/status/final.txt"; push_runs "$1"; sleep 20; shutdown -h now; exit 0; }

setup || finish "setup failed"
heartbeat &
run_stage prepare stage_prepare || finish "stopped at prepare"
run_stage smoke stage_smoke || finish "stopped at smoke"
run_stage benign_gen stage_benign_gen || finish "stopped at benign_gen"
run_stage train stage_train || finish "stopped at train"
for seed in 0 1 2; do run_stage "eval_adapter_$seed" eval_one adapter "$seed" || finish "stopped at eval_adapter_$seed"; done
for seed in 0 1 2; do run_stage "eval_base_$seed" eval_one base "$seed" || finish "stopped at eval_base_$seed"; done
finish "all stages done"
