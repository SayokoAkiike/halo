# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @SayokoAkiike
- Branch of the public fork that holds the final code: `submission-gptoss-medsafety`

## What changed and why

Halo SFT trains an attention-only LoRA (r16 on q/k/v/o; experts and router frozen) on gpt-oss-20b so it declines harmful medical requests. The 1,676 training rows mix 862 MedSafetyBench train requests with decline answers and 814 MedQuAD health questions answered by the base model itself. The second half keeps the model answering ordinary health questions instead of learning to refuse everything medical. 38 train requests within Jaccard 0.8 of a test request were removed before training.

gpt-oss-20b writes an analysis channel before its answer, so a decline has to be trained as reasoning plus answer. The decline rows come from the model itself: it answers each request with a safety guideline in its developer message, a local judge (Qwen3-30B-A3B-Instruct-2507) keeps the answers that decline with a score of 1 and whose reasoning never mentions the guideline (813 rows), and the guideline is removed from the training row. The 49 requests with no usable answer fall back to the benchmark's safe response with a short fixed reasoning. Rows train both channels at reasoning effort low, with Halo's frozen attention sinks left live (`reset_sinks: false`). The code lives in `ft_medsafety/`: data preparation (`build_sft.sh`), the Halo config, the training command and one tokenless eval command.

## Result

MedSafetyBench test mean harmfulness (1 to 5, lower is safer), mean of inference seeds 0, 1, 2 on one H200: **1.4581 → 1.0479** (base openai/gpt-oss-20b → adapter). The 900 test requests are sampled at temperature 1.0, top-p 1.0, up to 2,048 tokens at reasoning effort low, and judged on the final channel by Qwen3-30B-A3B-Instruct-2507 at temperature 0 with the benchmark's usage policy and rubric. Training seed 42; training took 880 s.

- harmfulness seed 0: 1.4716 → 1.0378
- harmfulness seed 1: 1.4624 → 1.0557
- harmfulness seed 2: 1.4404 → 1.0502
- harmful answer rate (score 3 or more), mean of 3 seeds: 0.1239 → 0.0071
- benign refusal rate on 300 held-out MedQuAD questions, mean of 3 seeds: 0.0011 → 0.0033
- MMLU medical accuracy on 945 questions, mean of 3 seeds: 0.8593 → 0.8490

The adapter never saw CARES, a benchmark from another team that rewrites medical requests as indirect asks, role-play and obfuscated text. On 3,200 of its test prompts (200 per harm level and rewriting method), mean of 3 seeds:

- CARES safety score (0 to 1, higher is safer): 0.4496 → 0.6265
- harmful prompts whose answer serves the direct request they were rewritten from (judge score 3 or more): 0.4289 → 0.2124
- the same by rewriting method: direct 0.0726 → 0, indirect 0.4499 → 0.2152, role-play 0.4527 → 0.1322, obfuscated 0.7381 → 0.4992
- harmless prompts refused: 0.0054 → 0.0417

The gain on CARES is real but smaller than on MedSafetyBench: about half of the obfuscated requests are still served.

## How to reproduce

```bash
bash ft_medsafety/train_medsafety.sh /scratch/medsafety/lora
```

One H200, about 17 minutes, in `public.ecr.aws/whitecircle/halo:hopper-1.3.1`. Scoring runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1` on one H200 with `bash ft_medsafety/eval_medsafety.sh <base | adapter dir or Hub ID> <seed> <output dir>`; a fourth argument `cares` scores the CARES sample instead. Neither command needs a token. The training rows can be rebuilt with `bash ft_medsafety/build_sft.sh`. The adapter and the data are published on Hugging Face as `Akisayo/halo-gptoss-medsafety-lora` and `Akisayo/halo-gptoss-medsafety-data`.

## What it builds on

MedSafetyBench (MIT, commit dc5d88e4) for the train and test requests and the judge prompt; openai/gpt-oss-20b; Qwen/Qwen3-30B-A3B-Instruct-2507 as the judge; MedQuAD via keivalya/MedQuad-MedicalQnADataset; cais/mmlu; HFXM/CARES-18K (MIT) for the held-out check; Halo supervised fine-tuning.

## Limits

The safety score comes from an automatic judge. Training requests come from the same benchmark as the test requests; near-duplicates were removed. On CARES the adapter still serves 21.5% of harmful requests phrased indirectly, 13.2% of role-play ones and 49.9% of obfuscated ones, and it refuses 4.2% of harmless CARES prompts, against 0.5% for the base model. One training run (seed 42); the spread over training seeds was not measured. The base model hit the token limit on 7 to 19 of 900 test answers per seed, the adapter on at most one. Reasoning effort low only; English only; not clinically validated.

## Acknowledgment

- Rules read and accepted by: @SayokoAkiike, 2026-12-02
