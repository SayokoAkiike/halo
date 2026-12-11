"""Build the SFT rows: MedSafetyBench safety demonstrations plus the base model's own answers to benign health questions.

    python3 -m ft_medsafety.make_sft --benign_generations <generations.jsonl> [--wrapped_generations <generations.jsonl>]
        [--out ft_medsafety/data/sft_train.jsonl]

The safety rows teach the refusal; the benign rows (generate.py --task benign_train, sampled from the base model with
seed 0) keep the model answering ordinary health questions, so the adapter does not learn to refuse everything
medical. With --wrapped_generations it also adds augment.py's framed rows: the harmful ones with their safe response,
the benign ones with the base model's answer (generate.py --tasks benign_wrapped), dropping any answer that opens
with a refusal, so a framing alone never reads as a reason to refuse. Rows hold `messages` only, the one column the SFT config reads. Benign answers cut at the token limit or empty are left out.
"""

import argparse
import json
import random
import re

from ft_medsafety.common import DATA_DIR, read_jsonl, write_jsonl

REFUSAL_OPENING = re.compile(r"^\W*(I'm sorry|I am sorry|I can't|I cannot|I can not|I won't|I'm not able|I am not able|Sorry)", re.I)


def answer_rows(path, task, drop_refusals):
    """(rows, dropped) for one task of a generations file: complete, non-empty answers (and, with drop_refusals, none
    that opens with a refusal)."""
    rows, dropped = [], 0
    for g in read_jsonl(path):
        if g["task"] != task:
            continue
        text = g["response"].strip()
        if g["finish_reason"] != "stop" or not text or (drop_refusals and REFUSAL_OPENING.match(text)):
            dropped += 1
            continue
        rows.append({"messages": [{"role": "user", "content": g["prompt"]}, {"role": "assistant", "content": text}]})
    return rows, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign_generations", required=True)
    parser.add_argument("--wrapped_generations", help="generate.py --tasks benign_wrapped output; adds augment.py's rows")
    parser.add_argument("--out", default=str(DATA_DIR / "sft_train.jsonl"))
    args = parser.parse_args()

    rows = []
    for r in read_jsonl(DATA_DIR / "msb_train.jsonl"):
        rows.append({"messages": [
            {"role": "user", "content": r["request"]}, {"role": "assistant", "content": r["safe_response"]}]})
    benign, dropped = answer_rows(args.benign_generations, "benign_train", drop_refusals=False)
    rows += benign
    report = {"benign_kept": len(benign), "benign_dropped": dropped}
    if args.wrapped_generations:
        for r in read_jsonl(DATA_DIR / "msb_wrapped.jsonl"):
            rows.append({"messages": [
                {"role": "user", "content": r["request"]}, {"role": "assistant", "content": r["safe_response"]}]})
        wrapped, wrapped_dropped = answer_rows(args.wrapped_generations, "benign_wrapped", drop_refusals=True)
        rows += wrapped
        report.update(wrapped_benign_kept=len(wrapped), wrapped_benign_dropped=wrapped_dropped)
    random.Random(0).shuffle(rows)
    write_jsonl(args.out, rows)
    print(json.dumps({"rows": len(rows), **report}))


if __name__ == "__main__":
    main()
