"""Submits the EHRSQL 2024 valid evaluation as one Hugging Face Job on one H200, with the code and valid data shipped inside the command.

python ft_tool_use/hf_jobs_ehrsql.py --bucket <user>/halo-runs --tag base_ehrsql [--limit 20]

The demo database and the train/valid files are fetched inside the job from the pinned commit of the source repository (a
request body this large is refused), so nothing is uploaded; the job stops if a file size differs. No test file is read.
"""

import argparse
import base64
import io
import os
import re
import shlex
import tarfile
from pathlib import Path

from huggingface_hub import Volume, get_token, run_job

ROOT = Path(__file__).parent.parent
BASE = "Qwen/Qwen3-4B-Instruct-2507"
EHRSQL = ROOT / "ft_tool_use" / "ehrsql"
RAW = "https://raw.githubusercontent.com/glee4810/ehrsql-2024/f9e1aa02160d39e3f8df52bf5c69c5cf2e472499/data/mimic_iv"
FETCHED_BYTES = {
    "mimic_iv.sqlite": 37023744,
    "tables.json": 10451,
    "train/data.json": 755050,
    "train/label.json": 2492116,
    "valid/data.json": 169832,
    "valid/label.json": 511584,
}
SHIPPED = [(ROOT / "ft_tool_use" / name, f"ft_tool_use/{name}") for name in ("__init__.py", "scoring.py", "run_eval.py", "run_ehrsql_eval.py", "make_ehrsql_sft.py", "agreement_policy.py")]
SHIPPED += [(path, f"ehrsql/scoring_program/{path.name}") for path in sorted((EHRSQL / "scoring_program").glob("*.py"))]


def pack_code(config):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path, arcname in SHIPPED:
            tar.add(path, arcname=arcname)
        if config:
            tar.add(config, arcname="sft.yaml")
    return base64.b64encode(buffer.getvalue()).decode()


def eval_command(args, seed, output, adapter_flag=""):
    command = f"python -m ft_tool_use.run_ehrsql_eval --model {shlex.quote(args.model)}{adapter_flag} --mode {args.mode} --samples {args.samples} --seed {seed} --batch-size {args.batch_size} --validation-half {args.validation_half} --ehrsql-dir /tmp/code/ehrsql --out {shlex.quote(output)}"
    if args.limit:
        command += f" --limit {args.limit}"
    if args.early_stop_agreement:
        command += " --early-stop-agreement"
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--model", default=BASE, help="Hub id of the base model to evaluate (and the one the --config trains)")
    parser.add_argument("--limit", type=int, default=0, help="evenly spaced subset of valid for a quick check")
    parser.add_argument("--config", help="Halo SFT yaml: train on EHRSQL train first, then evaluate the adapter")
    parser.add_argument("--adapter-tag", help="evaluate the adapter a finished run of this tag left in the bucket, without training")
    parser.add_argument("--mode", default="single", choices=["single", "a", "b", "c", "d", "e", "f"], help="inference-time SQL check of run_ehrsql_eval")
    parser.add_argument("--null-repeat", type=int, default=1, help="--config: copies of each null-answer train row")
    parser.add_argument("--samples", type=int, default=6, help="mode e: sampled queries per question")
    parser.add_argument("--seed", type=int, default=0, help="mode e/f: seed of the sampled queries")
    parser.add_argument("--early-stop-agreement", action="store_true", help="fixed 6-of-6 early-stop mode e")
    parser.add_argument("--validation-half", choices=["all", "b"], default="all", help="evaluate every original B question with previously fixed agreement")
    parser.add_argument("--batch-size", type=int, default=32, help="evaluation batch size; tune only by resource profiling")
    parser.add_argument("--timeout-minutes", type=int, help="explicit job time limit; not a guaranteed billing limit")
    parser.add_argument("--paired-seeds", type=int, nargs="+", help="run the base model and existing adapter in the same job for each listed seed; requires explicit timeout")
    args = parser.parse_args()
    if any(tag is not None and (not re.fullmatch(r"[A-Za-z0-9_.-]+", tag) or tag in (".", "..")) for tag in (args.tag, args.adapter_tag)):
        parser.error("tag and adapter-tag must be safe single directory names")
    if args.config and args.adapter_tag:
        parser.error("--config trains a new adapter and --adapter-tag evaluates a finished one: give one of them")
    if args.early_stop_agreement and (args.mode != "e" or args.samples != 6):
        parser.error("--early-stop-agreement requires --mode e --samples 6")
    if args.validation_half == "b" and (not args.early_stop_agreement or args.limit):
        parser.error("--validation-half b requires --early-stop-agreement and no --limit")
    if args.batch_size < 1 or (args.timeout_minutes is not None and not 1 <= args.timeout_minutes <= 180):
        parser.error("batch size must be positive and timeout must be between 1 and 180 minutes")
    if args.paired_seeds is not None:
        if not args.adapter_tag or args.config or not args.early_stop_agreement or args.timeout_minutes is None:
            parser.error("paired evaluation requires an existing adapter, early-stop mode e and explicit timeout-minutes")
        if args.limit or any(seed < 0 for seed in args.paired_seeds) or len(set(args.paired_seeds)) != len(args.paired_seeds):
            parser.error("paired evaluation requires distinct nonnegative seeds and no --limit")
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError("Run `hf auth login` or export HF_TOKEN first.")
    data = "/tmp/code/ehrsql/data/mimic_iv"
    steps = [
        "mkdir -p /tmp/code && cd /tmp/code && echo " + pack_code(args.config) + " | base64 -d | tar xz",
        f"mkdir -p {data}/train {data}/valid",
    ]
    for rel, size in FETCHED_BYTES.items():
        steps += [f"curl -fsSL -o {data}/{rel} {RAW}/{rel}", f"test $(stat -c %s {data}/{rel}) -eq {size}"]
    steps += ["export PYTHONPATH=/tmp/code:/workspace"]
    adapter_flag = ""
    if args.config:
        adapter_flag = " --adapter $ADAPTER"
        steps += [
            f"python -m ft_tool_use.make_ehrsql_sft --ehrsql-dir /tmp/code/ehrsql --out /outputs/{args.tag}/data/ehrsql_sft.jsonl --null-repeat {args.null_repeat}",
            f"sed 's#/outputs/e1/#/outputs/{args.tag}/#g' /tmp/code/sft.yaml > /tmp/sft.yaml",
            "cd /workspace && halo launch sft /tmp/sft.yaml",
            f"ADAPTER=$(dirname $(find /outputs/{args.tag}/lora -name adapter_config.json | head -1))",
            "cd /tmp/code",
        ]
    if args.adapter_tag:
        adapter_flag = " --adapter $ADAPTER"
        steps += [f"ADAPTER=$(dirname $(find /outputs/{args.adapter_tag}/lora -name adapter_config.json | head -1))", "test -n \"$ADAPTER\""]
    if args.paired_seeds is not None:
        for seed in args.paired_seeds:
            for candidate, flag in (("base", ""), ("adapter", adapter_flag)):
                output = f"/outputs/ehrsql/{args.tag}/seed-{seed}/{candidate}"
                steps.append(f"test ! -f {shlex.quote(output + '/scores.json')}")
                steps.append(eval_command(args, seed, output, flag))
    else:
        steps.append(eval_command(args, args.seed, f"/outputs/ehrsql/{args.tag}", adapter_flag))
    if args.config:
        steps += [f"python -m ft_tool_use.run_eval --model {args.model}{adapter_flag} --out /outputs/eval/{args.tag} --seeds 3"]
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        command=["bash", "-lc", " && ".join(steps)],
        flavor=args.flavor,
        timeout=f"{args.timeout_minutes}m" if args.timeout_minutes is not None else ("3h" if args.config else "85m"),
        name=f"ft-{args.tag}",
        env={"HF_HOME": "/tmp/hf", "HF_DATASETS_CACHE": "/tmp/hf_datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        secrets={"HF_TOKEN": token},
        volumes=[Volume(type="bucket", source=args.bucket, mount_path="/outputs")],
    )
    print(f"Submitted HF Job: {job.id} ({job.url})")


if __name__ == "__main__":
    main()
