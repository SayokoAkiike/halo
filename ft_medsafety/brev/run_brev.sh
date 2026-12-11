#!/usr/bin/env bash
# Runs ft_medsafety/nebius/run_pipeline.sh on a Brev VM that has no access to the private repository: the code is
# copied to /scratch/medsafety/code by hand, results stay on the VM under /scratch/medsafety/runs and are fetched from
# there, and the VM is deleted from the Brev console (the script never powers it off).
#   sudo bash /scratch/medsafety/code/ft_medsafety/brev/run_brev.sh
# Rerun the same command after a fix: finished stages (runs/status/<stage>.done) are skipped.
set -euo pipefail
S=/scratch/medsafety
CODE=$S/code
[[ -f $CODE/ft_medsafety/nebius/run_pipeline.sh ]] || { echo "Copy the code to $CODE first" >&2; exit 2; }
if [[ ! -d $CODE/.git ]]; then
  git -C "$CODE" init -q
  git -C "$CODE" add -A
  git -C "$CODE" -c user.name=brev -c user.email=brev@localhost commit -qm snapshot
fi
cat > /etc/medsafety.env <<'EOF'
REPO_SSH=/nonexistent
CODE_BRANCH=ft-gemma-medsafety
RUNS_BRANCH=ft-gemma-runs
GIT_NAME="ft-gemma Brev VM"
GIT_EMAIL="228487143+SayokoAkiike@users.noreply.github.com"
WAIT_MIN=0
EOF
# No remote to push to and nothing to power off: a failed stage stops the run, and the VM stays up for inspection.
sed -e 's#git push -q origin "HEAD:$RUNS_BRANCH"#true#' -e 's#shutdown -h now#true#' \
  "$CODE/ft_medsafety/nebius/run_pipeline.sh" > /run/medsafety_pipeline.sh
nohup bash /run/medsafety_pipeline.sh > "$S/nohup.log" 2>&1 &
echo "started pid $! (log: $S/pipeline.log)"
