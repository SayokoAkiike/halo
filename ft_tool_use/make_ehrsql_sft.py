"""Writes EHRSQL 2024 SFT rows from train only: the question with the schema prompt, answered by the gold SQL or by null.

python -m ft_tool_use.make_ehrsql_sft --ehrsql-dir <dir> --out <file.jsonl>

A train row is dropped when its question (case and punctuation aside), a near copy of it (word-set Jaccard >= 0.9) or its
gold SQL also occurs in valid, so valid stays a held-out measure. Valid is read only to find these overlaps.
"""

import argparse
import json
import random
import re
from pathlib import Path

from ft_tool_use.run_ehrsql_eval import PROMPT, load_schema

JACCARD_LIMIT = 0.9


def normalize(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def jaccard(a, b):
    return len(a & b) / len(a | b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ehrsql-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--null-repeat", type=int, default=1, help="copies of each null-answer row, to move the null share toward valid's")
    args = parser.parse_args()
    data = Path(args.ehrsql_dir) / "data" / "mimic_iv"
    train = json.loads((data / "train" / "data.json").read_text())["data"]
    train_labels = json.loads((data / "train" / "label.json").read_text())
    valid = json.loads((data / "valid" / "data.json").read_text())["data"]
    valid_labels = json.loads((data / "valid" / "label.json").read_text())
    valid_words = [set(normalize(r["question"]).split()) for r in valid]
    valid_questions = {normalize(r["question"]) for r in valid}
    valid_sql = {normalize(sql) for sql in valid_labels.values() if sql != "null"}

    schema = load_schema(data / "mimic_iv.sqlite")
    rows, dropped = [], {"question": 0, "near_copy": 0, "sql": 0}
    for record in train:
        question, sql = normalize(record["question"]), train_labels[record["id"]]
        words = set(question.split())
        if question in valid_questions:
            dropped["question"] += 1
        elif any(jaccard(words, other) >= JACCARD_LIMIT for other in valid_words):
            dropped["near_copy"] += 1
        elif sql != "null" and normalize(sql) in valid_sql:
            dropped["sql"] += 1
        else:
            answer = "null" if sql == "null" else f"```sql\n{sql}\n```"
            prompt = PROMPT.format(schema=schema, question=record["question"])
            row = {"messages": [{"content": prompt, "role": "user"}, {"content": answer, "role": "assistant"}]}
            rows.extend([row] * (args.null_repeat if sql == "null" else 1))
    random.Random(0).shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    nulls = sum(r["messages"][1]["content"] == "null" for r in rows)
    print(json.dumps({"ehrsql_sft": {"train": len(train), "rows": len(rows), "null_rows": nulls, "dropped": dropped}}))


if __name__ == "__main__":
    main()
