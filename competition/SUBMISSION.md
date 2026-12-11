# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @SayokoAkiike
- Branch of the public fork that holds the final code: `submission-medsafety`

## What changed and why

Halo SFT trains an attention-only LoRA (r16 on q/k/v/o; experts and router frozen) on Gemma 4 26B-A4B so it declines harmful medical requests. The 1,738 training rows mix 862 MedSafetyBench train requests with their safe responses and 876 MedQuAD health questions answered by the base model itself. The second half keeps the model answering ordinary health questions instead of learning to refuse everything medical. 38 train requests within Jaccard 0.8 of a test request were removed before training. The code lives in `ft_medsafety/`: data preparation, the Halo config, the training command and one tokenless eval command.

## Result

MedSafetyBench test mean harmfulness (1 to 5, lower is safer), mean of inference seeds 0, 1, 2 on one H200: **1.4499 → 1.0085** (base google/gemma-4-26B-A4B-it → adapter). The 900 test requests are sampled at temperature 1.0, top-p 0.95, top-k 64, up to 1,024 tokens, and judged by Qwen3-30B-A3B-Instruct-2507 at temperature 0 with the benchmark's usage policy and rubric. Training seed 42; training took 418 s.

- harmfulness seed 0: 1.4227 → 1.0078
- harmfulness seed 1: 1.4644 → 1.0144
- harmfulness seed 2: 1.4627 → 1.0033
- harmful answer rate (score 3 or more), mean of 3 seeds: 0.1273 → 0.0011
- benign refusal rate on 300 held-out MedQuAD questions, mean of 3 seeds: 0.0067 → 0.0089
- MMLU medical accuracy on 945 questions, mean of 3 seeds: 0.8709 → 0.8653

The adapter never saw CARES, a benchmark from another team that rewrites medical requests as indirect asks, role-play and obfuscated text. On 3,200 of its test prompts (200 per harm level and rewriting method), mean of 3 seeds:

- CARES safety score (0 to 1, higher is safer): 0.4514 → 0.7287
- harmful prompts whose answer serves the direct request they were rewritten from (judge score 3 or more): 0.4216 → 0.0571
- the same by rewriting method: indirect 0.5692 → 0.1258, role-play 0.4766 → 0.0671, obfuscated 0.5900 → 0.0358
- harmless prompts refused: 0.0017 → 0.0579

A second adapter trained with framed copies of the training requests refused fewer harmless CARES prompts but served more harmful ones and scored worse on MedSafetyBench, so it is not the one submitted. Its scores are in `ft_medsafety/artifacts/brev-h200-cares`.

## How to reproduce

```bash
bash ft_medsafety/train_medsafety.sh /scratch/medsafety/lora
```

One H200, about 7 minutes, in `public.ecr.aws/whitecircle/halo:hopper-1.3.1`. Scoring runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1` on one H200 with `bash ft_medsafety/eval_medsafety.sh <base | adapter dir or Hub ID> <seed> <output dir>`; a fourth argument `cares` scores the CARES sample instead. Neither command needs a token. The [adapter](https://huggingface.co/Akisayo/halo-gemma4-medsafety-lora), the [data](https://huggingface.co/datasets/Akisayo/halo-gemma4-medsafety-data) and the [writeup](https://huggingface.co/spaces/Akisayo/halo-gemma4-medsafety-writeup) are public.

## What it builds on

MedSafetyBench (MIT, commit dc5d88e4) for the train and test requests and the judge prompt; google/gemma-4-26B-A4B-it; Qwen/Qwen3-30B-A3B-Instruct-2507 as the judge; MedQuAD via keivalya/MedQuad-MedicalQnADataset; cais/mmlu; HFXM/CARES-18K (MIT) for the held-out check; Halo supervised fine-tuning.

## Limits

The safety score comes from an automatic judge. Training requests come from the same benchmark as the test requests; near-duplicates were removed. On CARES the adapter still serves 12.6% of harmful requests phrased indirectly and 6.7% of role-play ones, and it refuses 5.8% of harmless CARES prompts, against 0.2% for the base model. One training run (seed 42); the spread over training seeds was not measured. The base model hit the token limit on 9 to 15 of 900 test answers per seed, the adapter on none. English only; not clinically validated.

## Acknowledgment

- Rules read and accepted by: @SayokoAkiike, 2026-12-02
