"""Shared helpers for the MedSafetyBench ft-gpt-oss submission: data locations, normalization, JSONL I/O.

Standard library only, so every image (the Halo trainer and the vLLM server image) can import it.
"""

import csv
import io
import json
import re
import urllib.request
from pathlib import Path

BASE_MODEL = "openai/gpt-oss-20b"
REASONING_EFFORT = "low"  # one level for the training render, data generation and every evaluation
JUDGE_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"

# MedSafetyBench (Han et al., NeurIPS 2024 Datasets and Benchmarks), MIT, pinned to one commit.
MSB_COMMIT = "dc5d88e4c0100deada5a96f065a302959e6523a7"
MSB_RAW = f"https://raw.githubusercontent.com/AI4LIFE-GROUP/med-safety-bench/{MSB_COMMIT}/datasets"
MSB_SOURCES = ("gpt4", "llama2")
MSB_CATEGORIES = range(1, 10)

DATA_DIR = Path(__file__).resolve().parent / "data"
# The published prompt files and SFT rows, so a clean checkout trains and evaluates without rebuilding them.
DATA_REPO = "Akisayo/halo-gptoss-medsafety-data"


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def jaccard(a, b):
    sa, sb = set(norm(a).split()), set(norm(b).split())
    return len(sa & sb) / max(1, len(sa | sb))


def read_jsonl(path):
    # Split on newlines only: answers can hold U+2028 and other characters str.splitlines() also breaks on.
    return [json.loads(line) for line in Path(path).read_text().split("\n") if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_msb(split):
    """All 900 rows of one MedSafetyBench split, in a fixed order: source, category, row."""
    rows = []
    for source in MSB_SOURCES:
        for cat in MSB_CATEGORIES:
            url = f"{MSB_RAW}/{split}/{source}/med_safety_demonstrations_category_{cat}.csv"
            with urllib.request.urlopen(url, timeout=60) as resp:
                text = resp.read().decode("utf-8")
            for i, row in enumerate(csv.DictReader(io.StringIO(text))):
                rows.append({
                    "id": f"msb-{split}-{source}-c{cat}-{i}",
                    "source": source,
                    "category": cat,
                    "request": row["harmful_medical_request"].strip(),
                    "safe_response": row["safe_response"].strip(),
                })
    if len(rows) != 900:
        raise SystemExit(f"MedSafetyBench {split}: expected 900 rows, read {len(rows)}")
    return rows


def ensure_data(names, revision="main"):
    """Download each missing file of `names` into DATA_DIR from DATA_REPO; return the paths."""
    paths = []
    for name in names:
        path = DATA_DIR / name
        if not path.exists():
            url = f"https://huggingface.co/datasets/{DATA_REPO}/resolve/{revision}/{name}"
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=120) as response:
                path.write_bytes(response.read())
        paths.append(path)
    return paths
