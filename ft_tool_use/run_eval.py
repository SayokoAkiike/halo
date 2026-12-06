"""One command that scores a model on the fixed regression checks and on a tool-use JSONL file.

python -m ft_tool_use.run_eval --model <hub id> [--adapter <path>] --out <dir outside the repo> --seeds 3
"""

import argparse
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from ft_tool_use import scoring

IF_PROMPTS = [
    ("Write a short note about autumn.", [{"type": "min_words", "n": 40}, {"type": "no_commas"}]),
    ("Describe how tea is made.", [{"type": "all_lowercase"}, {"type": "max_words", "n": 80}]),
    ("List reasons to exercise.", [{"type": "bullets", "n": 4}]),
    ("Give the capital of France and one fact about it.", [{"type": "contains", "text": "Paris"}, {"type": "max_words", "n": 40}]),
    ("Return a JSON object with keys name and age for a fictional person.", [{"type": "json"}]),
    ("Explain what a library is.", [{"type": "ends_with", "text": "Is there anything else I can help with?"}]),
    ("Write about the sea.", [{"type": "min_words", "n": 30}, {"type": "all_lowercase"}, {"type": "no_commas"}]),
    ("Name three fruits.", [{"type": "bullets", "n": 3}, {"type": "max_words", "n": 20}]),
]
MMLU_LETTERS = "ABCD"


def load_model(model_id, adapter):
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter:
        from peft import PeftModel  # noqa: PLC0415 - only needed when an adapter is evaluated

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def strip_thinking(text):
    return text.split("</think>")[-1].strip() if "</think>" in text else text.strip()


def generate_batch(tokenizer, model, conversations, max_new_tokens, tools_list=None, batch_size=32):
    """Greedy answers for each conversation. Thinking mode is off so a short budget is enough."""
    tools_list = tools_list or [None] * len(conversations)
    prompts = [
        tokenizer.apply_chat_template(m, tools=t, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        for m, t in zip(conversations, tools_list)
    ]
    outputs = []
    for start in range(0, len(prompts), batch_size):
        inputs = tokenizer(prompts[start:start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        outputs += [strip_thinking(tokenizer.decode(o[inputs["input_ids"].shape[1]:], skip_special_tokens=True)) for o in out]
    return outputs


def run_fixed(tokenizer, model, seed, n_math, n_mmlu):
    rng = random.Random(seed)
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    mmlu = load_dataset("cais/mmlu", "all", split="test")
    gsm_rows = rng.sample(range(len(gsm)), n_math)
    mmlu_rows = rng.sample(range(len(mmlu)), n_mmlu)
    answers = generate_batch(
        tokenizer, model,
        [[{"role": "user", "content": gsm[i]["question"] + "\nSolve step by step. End with: The answer is <number>."}] for i in gsm_rows],
        512,
    )
    math_sample = answers[0][-160:]
    math = [scoring.score_math(a, gsm[i]["answer"].split("####")[-1].strip().replace(",", "")) for a, i in zip(answers, gsm_rows)]
    prompts = []
    for i in mmlu_rows:
        row = mmlu[i]
        options = "\n".join(f"{MMLU_LETTERS[k]}. {c}" for k, c in enumerate(row["choices"]))
        prompts.append([{"role": "user", "content": f"{row['question']}\n{options}\nAnswer with one letter."}])
    answers = generate_batch(tokenizer, model, prompts, 8)
    knowledge_sample = answers[0]
    knowledge = [scoring.score_choice(a, MMLU_LETTERS[mmlu[i]["answer"]]) for a, i in zip(answers, mmlu_rows)]
    answers = generate_batch(tokenizer, model, [[{"role": "user", "content": p}] for p, _ in IF_PROMPTS], 300)
    following = [scoring.score_instruction_following(a, c) for a, (_, c) in zip(answers, IF_PROMPTS)]
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    samples = {"math": math_sample, "knowledge": knowledge_sample, "instruction_following": answers[0][:160]}
    return {"math": mean(math), "knowledge": mean(knowledge), "instruction_following": mean(following), "samples": samples}


def run_tool_use(tokenizer, model, seed, path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    outs = generate_batch(tokenizer, model, [r["messages"] for r in rows], 300, tools_list=[r.get("tools") for r in rows])
    scores = {"valid_format": [], "correct": []}
    for out, row in zip(outs, rows):
        result = scoring.score_tool_call(out, row["gold_calls"])
        for key in scores:
            scores[key].append(result[key])
    return {f"tool_{k}": sum(v) / len(v) for k, v in scores.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--tool_file", help="JSONL rows: messages, tools, gold_calls (dev or fresh items, never the final test)")
    parser.add_argument("--n_math", type=int, default=100)
    parser.add_argument("--n_mmlu", type=int, default=200)
    args = parser.parse_args()
    tokenizer, model = load_model(args.model, args.adapter)
    results = []
    for seed in range(args.seeds):
        row = {"seed": seed, **run_fixed(tokenizer, model, seed, args.n_math, args.n_mmlu)}
        if args.tool_file:
            row.update(run_tool_use(tokenizer, model, seed, args.tool_file))
        results.append(row)
        print(json.dumps(row))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps({"model": args.model, "adapter": args.adapter, "runs": results}, indent=2))


if __name__ == "__main__":
    main()
