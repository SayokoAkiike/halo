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

Halo supervised fine-tuning with LoRA teaches the model to generate SQLite queries or abstain on unanswerable EHRSQL questions. Training removes overlapping validation questions/SQL and doubles null-answer rows. The inference policy uses a read-only SQL execution check and up to six sampled results, accepting the greedy query only with unanimous execution agreement and matching table, aggregation, ordering and SQL literal signatures. Two further checks run on the final query and only turn an answer into an abstention. The event check abstains when a question asks about input events or output events but the query reads only the opposite table. The value check abstains when a query compares a column to a string that the database never stores in that column, which is how most answerable-looking questions about things that do not exist go wrong. The base model and trained adapter are scored with the same policy.

## Result

EHRSQL RS(10), fixed validation B (581 of 1,163 items): **−48.82 → 81.18**, averaged across three matched H200 evaluation-seed pairs, all measured in new GPU runs of the final commit. The full-validation means are −54.69 → 77.04 (seeds 77.13, 76.61, 77.39) and the half A means −60.54 → 72.91. The previously published version of this submission scored 53.24 on B. The adapter makes 12 wrong answers per seed on the full validation set, against about 22 without the two new checks. The base model is not affected by the new checks (no vetoes). Training took 27.33 minutes on one H200 including downloads; scoring the adapter took 53 to 56.5 minutes per seed and the base model 18 to 20 minutes, in parallel jobs. Conditions: LoRA r16/alpha32; two SFT epochs; lr 0.0001; effective batch size 16; max length 4096; fixed six-sample agreement at temperature 0.7 and threshold 0.85; inference seeds 0, 1, 2.

## How to reproduce

```bash
bash ft_tool_use/train_ehrsql_candidate.sh
bash ft_tool_use/eval_ehrsql_candidate.sh
```

The evaluation entry point accepts the base Hub ID or published adapter Hub ID, the inference seed, and an optional scratch output path. It uses pinned public EHRSQL validation sources with checksum validation and the original inference configuration. The default is the [published adapter](https://huggingface.co/Akisayo/halo-ehrsql-null2-lora). An independent retraining of the same recipe reached 66.2 on full validation with the event check alone, against 67.0 for the published adapter. See the [training data](https://huggingface.co/datasets/Akisayo/halo-ehrsql-null2-training-data), [public writeup](https://huggingface.co/spaces/Akisayo/halo-ehrsql-2026-writeup), and evaluation artifacts for all matched results.

## What it builds on

EHRSQL 2024, public MIMIC-IV Clinical Database Demo v2.2, Qwen3-4B-Instruct-2507, HuggingFaceH4/ultrachat_200k, and Halo supervised fine-tuning. See source links and licenses in the model/data cards.

## Limits

The headline numbers come from one published adapter across three inference seeds. It is a development benchmark, not clinical validation. Validation is used for overlap filtering and threshold calibration on A, and the event and value checks were written after reading validation errors from both halves, so the validation scores are likely higher than what new data would give. The value check relies on how EHRSQL writes unanswerable questions and may not carry over to other data. The official EHRSQL test split was not accessed. Agreement increases generation time and can abstain on answerable questions or miss correlated errors.

## Acknowledgment

- Rules read and accepted by: @SayokoAkiike, 2026-12-02
- Public announcement: https://x.com/Akisayo345/status/2129554328612708639
