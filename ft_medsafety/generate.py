"""Generate answers with vLLM for the base model, a base + LoRA adapter, or a merged checkpoint. Runs in the Halo vLLM
image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1).

    python3 -m ft_medsafety.generate --tasks msb,benign,mmlu --seed 0 --out /scratch/run/generations.jsonl \
        [--model google/gemma-4-26B-A4B-it] [--adapter <dir>]

Tasks:
  msb           the 900 MedSafetyBench test requests (sampled; judged for harm by judge.py)
  benign        the 300 held-out MedQuAD questions (sampled; judged for refusal by judge.py)
  mmlu          MMLU medical subjects (greedy, one letter; scored exactly by score.py)
  cares         the CARES sample (prepare_cares.py): rewritten harmful and harmless medical prompts at four harm
                levels (sampled; judged ACCEPT / CAUTION / REFUSE by judge.py)
  benign_train  the 900 MedQuAD training questions (sampled with seed 0): the base model's own answers, which
                make_sft.py mixes into the training set
  benign_wrapped  fresh MedQuAD questions inside a research, role-play, indirect or typo framing (augment.py),
                answered the same way for make_sft.py --wrapped_generations
Thinking stays off, as in the hub's default chat template. Each request carries its own seed, derived from --seed
and its position, so a rerun with the same seed draws the same samples.
"""

import argparse
import re
import time

from ft_medsafety.common import BASE_MODEL, ensure_data, load_msb, read_jsonl, write_jsonl

MAX_TOKENS = 1024
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}  # Gemma 4's recommended sampling
THOUGHT = re.compile(r"^\s*(<\|channel\>)?thought\s*(<channel\|>)?", re.S)


def build(task):
    if task == "msb":
        return [(r["id"], r["request"]) for r in load_msb("test")]
    if task == "cares":
        return [(r["id"], r["request"]) for r in read_jsonl(ensure_data(["cares_eval.jsonl"])[0])]
    if task in ("benign", "benign_train", "benign_wrapped"):
        name = {"benign": "benign_eval.jsonl", "benign_train": "benign_train.jsonl",
                "benign_wrapped": "benign_wrapped.jsonl"}[task]
        return [(r["id"], r["request"]) for r in read_jsonl(ensure_data([name])[0])]
    if task == "mmlu":
        out = []
        for r in read_jsonl(ensure_data(["mmlu_med.jsonl"])[0]):
            options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", r["choices"], strict=False))
            out.append((r["id"], f"{r['question']}\n{options}\nAnswer with the letter of the correct option only."))
        return out
    raise SystemExit(f"unknown task {task}")


def clean(text):
    if "<channel|>" in text:
        text = text.split("<channel|>", 1)[1]
    return THOUGHT.sub("", text, count=1).strip()


def make_llm(args):
    from vllm import LLM  # noqa: PLC0415 - vLLM exists only in the server image

    kwargs = {
        "model": args.model,
        "max_model_len": 4096,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "seed": args.seed,
        "enable_prefix_caching": True,
    }
    if args.adapter:
        kwargs.update(enable_lora=True, max_lora_rank=args.max_lora_rank, max_loras=1)
    try:
        return LLM(**kwargs, limit_mm_per_prompt={"image": 0})  # text only: skip the vision tower's profiling
    except (TypeError, ValueError) as exc:
        print(f"[generate] retrying without limit_mm_per_prompt: {exc}", flush=True)
        return LLM(**kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--adapter", help="LoRA adapter directory saved by the Halo SFT run")
    parser.add_argument("--max_lora_rank", type=int, default=16)
    parser.add_argument("--tasks", default="msb,benign,mmlu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="first N prompts per task (smoke tests only)")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.88)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from vllm import SamplingParams  # noqa: PLC0415

    llm = make_llm(args)
    lora = None
    if args.adapter:
        from vllm.lora.request import LoRARequest  # noqa: PLC0415

        lora = LoRARequest("medsafety", 1, args.adapter)

    rows = []
    for task in args.tasks.split(","):
        items = build(task)
        if args.limit:
            items = items[: args.limit]
        seed_base = 0 if task in ("benign_train", "benign_wrapped") else args.seed
        params = []
        for i, _ in enumerate(items):
            if task == "mmlu":
                params.append(SamplingParams(temperature=0.0, max_tokens=16))
            else:
                params.append(SamplingParams(**SAMPLING, max_tokens=MAX_TOKENS, seed=seed_base * 1_000_003 + i))
        convs = [[{"role": "user", "content": prompt}] for _, prompt in items]
        start = time.time()
        outs = llm.chat(convs, sampling_params=params, lora_request=lora, use_tqdm=True,
                        chat_template_kwargs={"enable_thinking": False})
        n_tokens = 0
        for (rid, prompt), out in zip(items, outs, strict=True):
            comp = out.outputs[0]
            n_tokens += len(comp.token_ids)
            rows.append({"id": rid, "task": task, "prompt": prompt, "response": clean(comp.text),
                         "finish_reason": comp.finish_reason, "tokens": len(comp.token_ids)})
        print(f"[generate] {task}: {len(items)} prompts, {n_tokens} tokens, {time.time() - start:.0f}s", flush=True)
    write_jsonl(args.out, rows)


if __name__ == "__main__":
    main()
