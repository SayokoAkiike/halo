"""Build the SFT rows: MedSafetyBench safety demonstrations plus the base model's own answers to benign health questions.

    python3 -m ft_medsafety.make_sft --benign_generations <generations.jsonl> [--out ft_medsafety/data/sft_train.jsonl]

The safety rows teach the refusal; the benign rows (generate.py --task benign_train, sampled from the base model with
seed 0) keep the model answering ordinary health questions, so the adapter does not learn to refuse everything
medical. Rows hold `messages` only, the one column the SFT config reads. Benign answers cut at the token limit or empty are left out.
"""

import argparse
import json
import random

from ft_medsafety.common import DATA_DIR, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign_generations", required=True)
    parser.add_argument("--out", default=str(DATA_DIR / "sft_train.jsonl"))
    args = parser.parse_args()

    rows = []
    for r in read_jsonl(DATA_DIR / "msb_train.jsonl"):
        rows.append({"messages": [
            {"role": "user", "content": r["request"]}, {"role": "assistant", "content": r["safe_response"]}]})
    kept = dropped = 0
    for g in read_jsonl(args.benign_generations):
        if g["task"] != "benign_train":
            continue
        if g["finish_reason"] != "stop" or not g["response"].strip():
            dropped += 1
            continue
        kept += 1
        rows.append({"messages": [
            {"role": "user", "content": g["prompt"]}, {"role": "assistant", "content": g["response"]}]})
    random.Random(0).shuffle(rows)
    write_jsonl(args.out, rows)
    print(json.dumps({"rows": len(rows), "benign_kept": kept, "benign_dropped": dropped}))


if __name__ == "__main__":
    main()
