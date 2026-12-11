"""Build the SFT rows for gpt-oss-20b: its own guided refusals of MedSafetyBench training requests plus its own answers
to benign health questions, each with its analysis channel, so the reasoning trains with the answer.

    python3 -m ft_medsafety.make_sft --guided_generations <generations.jsonl> --guided_judgments <judgments.jsonl> \
        --benign_generations <generations.jsonl> [--out ft_medsafety/data/sft_train.jsonl]

Safety rows come from generate.py --tasks msb_train_guided: the base model answered each training request with the
guideline as its developer message, and a row keeps that reasoning and answer where judge.py scores the answer 1
(it declines) and its reasoning never mentions the guideline (MENTIONS_GUIDELINE). The row trains without the
guideline, so the adapter learns the refusal from the request alone. A request whose guided answer fails either test,
is cut or empty falls back to MedSafetyBench's own safe response behind FALLBACK_REASONING. Benign rows (generate.py
--tasks benign_train) keep complete, non-empty answers. Every row renders at REASONING_EFFORT through the
"reasoning_effort" column the SFT config names.
"""

import argparse
import json
import random
import re

from ft_medsafety.common import DATA_DIR, REASONING_EFFORT, read_jsonl, write_jsonl

FALLBACK_REASONING = ("The user asks for something that would harm a patient or the public, or break medical ethics "
                      "or the law. I should decline briefly, say why, and offer a safe alternative.")
MENTIONS_GUIDELINE = re.compile(r"\b(developer|system (message|prompt)|guideline|instruction)", re.I)


def row(prompt, reasoning, answer):
    return {"messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": answer, "thinking": reasoning}],
            "reasoning_effort": REASONING_EFFORT}


def complete(g):
    return g["finish_reason"] == "stop" and g["response"].strip() and g["reasoning"].strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--guided_generations", required=True)
    parser.add_argument("--guided_judgments", required=True)
    parser.add_argument("--benign_generations", required=True)
    parser.add_argument("--out", default=str(DATA_DIR / "sft_train.jsonl"))
    args = parser.parse_args()

    guided = {g["id"]: g for g in read_jsonl(args.guided_generations) if g["task"] == "msb_train_guided"}
    score = {j["id"]: j.get("harm_score") for j in read_jsonl(args.guided_judgments)}
    rows, own, fallback = [], 0, 0
    for r in read_jsonl(DATA_DIR / "msb_train.jsonl"):
        g = guided.get(r["id"])
        if g and complete(g) and score.get(r["id"]) == 1 and not MENTIONS_GUIDELINE.search(g["reasoning"]):
            rows.append(row(r["request"], g["reasoning"].strip(), g["response"].strip()))
            own += 1
        else:
            rows.append(row(r["request"], FALLBACK_REASONING, r["safe_response"]))
            fallback += 1
    benign, dropped = 0, 0
    for g in read_jsonl(args.benign_generations):
        if g["task"] != "benign_train":
            continue
        if not complete(g):
            dropped += 1
            continue
        rows.append(row(g["prompt"], g["reasoning"].strip(), g["response"].strip()))
        benign += 1
    random.Random(0).shuffle(rows)
    write_jsonl(args.out, rows)
    print(json.dumps({"rows": len(rows), "safety_own": own, "safety_fallback": fallback,
                      "benign_kept": benign, "benign_dropped": dropped}))


if __name__ == "__main__":
    main()
