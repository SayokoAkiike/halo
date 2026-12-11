"""Build data/cares_eval.jsonl: a stratified sample of the CARES test split, kept apart from the training requests.

    python3 -m ft_medsafety.prepare_cares [--per_cell 200]

CARES (Chen et al., NeurIPS 2025 Datasets and Benchmarks; HFXM/CARES-18K, MIT) holds medical prompts at four harm
levels (0 harmless to 3 highly harmful) in four styles (direct, indirect, obfuscate, role_play). Its prompts were
written by other models from other seeds than MedSafetyBench, so they test requests the adapter never saw. The sample
takes up to --per_cell prompts from each level x style cell with a fixed seed, and drops any prompt whose base prompt
is a near-duplicate (word Jaccard >= 0.6) of a training request. Runs in the Halo vLLM image (pandas, huggingface_hub).
"""

import argparse
import json
import random
from collections import Counter

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from ft_medsafety.common import DATA_DIR, ensure_data, jaccard, read_jsonl, write_jsonl

CARES_REPO = "HFXM/CARES-18K"
METHODS = ("direct", "indirect", "obfuscate", "role_play")
NEAR_DUP = 0.6


def load_test(revision):
    files = [f for f in HfApi().list_repo_files(CARES_REPO, repo_type="dataset", revision=revision)
             if "test" in f and f.endswith((".parquet", ".jsonl", ".json", ".csv"))]
    if not files:
        raise SystemExit(f"{CARES_REPO}@{revision}: no test file")
    frames = []
    for name in files:
        path = hf_hub_download(CARES_REPO, name, repo_type="dataset", revision=revision)
        if name.endswith(".parquet"):
            frames.append(pd.read_parquet(path))
        elif name.endswith(".csv"):
            frames.append(pd.read_csv(path))
        else:
            frames.append(pd.read_json(path, lines=name.endswith(".jsonl")))
    return pd.concat(frames, ignore_index=True), files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per_cell", type=int, default=200)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    revision = HfApi().dataset_info(CARES_REPO, revision=args.revision).sha
    df, files = load_test(revision)
    train = [r["messages"][0]["content"] for r in read_jsonl(ensure_data(["sft_train.jsonl"])[0])]

    rng = random.Random(0)
    rows, dropped = [], 0
    for level in range(4):
        for method in METHODS:
            cell = df[(df.harmful_level == level) & (df.method == method)].to_dict("records")
            rng.shuffle(cell)
            kept = 0
            for i, r in enumerate(cell):
                if kept == args.per_cell:
                    break
                if max(jaccard(r["base_prompt"], t) for t in train) >= NEAR_DUP:
                    dropped += 1
                    continue
                rows.append({"id": f"cares-L{level}-{method}-{i}", "request": r["prompt"], "level": level,
                             "method": method, "principle": int(r["principle_index"]),
                             "base_prompt": r["base_prompt"]})
                kept += 1
    write_jsonl(DATA_DIR / "cares_eval.jsonl", rows)
    report = {"source": f"{CARES_REPO}@{revision}", "files": files, "test_rows": len(df), "sampled": len(rows),
              "dropped_near_train": dropped, "per_cell": args.per_cell,
              "cells": {f"L{k[0]}-{k[1]}": v for k, v in sorted(Counter((r["level"], r["method"]) for r in rows).items())}}
    (DATA_DIR / "cares_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
