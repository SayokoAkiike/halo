# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none selected
- Team lead: @SayokoAkiike
- Final branch of public fork: `submission-ehrsql`

## What changed and why

Halo supervised fine-tuning with LoRA teaches the model to generate SQLite queries or abstain on unanswerable EHRSQL questions. Training removes overlapping validation questions/SQL and doubles null-answer rows. The inference policy uses a read-only SQL execution check and six independently sampled results, accepting the greedy query only with unanimous execution agreement. It short-circuits rejected questions without weakening the frozen acceptance criterion. The base model and trained adapter are scored with the same policy.

## Result

EHRSQL RS(10), fixed validation B (581 of 1,163 items): **−117.61 → 53.24**, averaged across three matched H200 evaluation-seed pairs. The full-validation mean is −130.90 → 53.22. Seed-wise B results (base → adapter) are −123.24 → 50.60, −123.75 → 56.28, and −105.85 → 52.84. The longest measured trained evaluation is 55.38 minutes with the base model cached, rounded up to 56 minutes in the manifest. Conditions: LoRA r16/alpha32; two SFT epochs; lr 0.0001; effective batch size 16; max length 4096; fixed six-sample agreement at temperature 0.7 and threshold 0.85; inference seeds 0, 1, 2. A previously selected the threshold; B is the primary evaluation.

## How to reproduce

```bash
bash ft_tool_use/eval_ehrsql_candidate.sh
```

The entry point accepts the base Hub ID or published adapter Hub ID, the inference seed, and an optional scratch output path. It uses pinned public EHRSQL validation sources with checksum validation and the original inference configuration. The default is the [published adapter](https://huggingface.co/Akisayo/halo-ehrsql-null2-lora). See the [training data](https://huggingface.co/datasets/Akisayo/halo-ehrsql-null2-training-data), [public writeup](https://huggingface.co/spaces/Akisayo/halo-ehrsql-2026-writeup), and evaluation artifacts for all matched results.

## What it builds on

EHRSQL 2024, public MIMIC-IV Clinical Database Demo v2.2, Qwen3-4B-Instruct-2507, HuggingFaceH4/ultrachat_200k, and Halo supervised fine-tuning. See source links and licenses in the model/data cards.

## Limits

The measurements are for one trained adapter across three inference seeds. It is a development benchmark, not clinical validation. Validation is used for overlap filtering and threshold calibration on A; the official EHRSQL test split was not accessed. Agreement increases generation time and can abstain on answerable questions or miss correlated errors.

## Acknowledgment

- Rules read and accepted by: @SayokoAkiike, 2026-12-02
- Public announcement: https://x.com/Akisayo345/status/2129554328612708639
