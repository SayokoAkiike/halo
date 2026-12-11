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

Halo supervised fine-tuning with LoRA teaches the model to generate SQLite queries or abstain on unanswerable EHRSQL questions. Training removes overlapping validation questions/SQL and doubles null-answer rows. The inference policy uses a read-only SQL execution check and up to six sampled results, accepting the greedy query only with unanimous execution agreement and matching table, aggregation, ordering and SQL literal signatures. Three further checks run on the final query and only turn an answer into an abstention. The event check abstains when a question asks about input events or output events, with or without a qualifying word, but the query reads only the opposite table. The value check abstains when a query compares a column to a string that the database never stores in that column, which is how most answerable-looking questions about things that do not exist go wrong. The chart check abstains when a question asks for a chart, plot or histogram, which a SQL answer cannot give. The base model and trained adapter are scored with the same policy.

## Result

EHRSQL RS(10), fixed validation B (581 of 1,163 items; B is no longer held out, see Limits): **-48.82 → 81.18**, averaged across three matched H200 evaluation-seed pairs, all measured in new GPU runs of commit e71020b1. The full-validation means are -53.43 → 80.65 (seeds 80.74, 80.22, 81.00) and the half A means -58.02 → 80.13. The previously published version of this submission scored 53.24 on B. The adapter makes 8 wrong answers per seed on the full validation set, against about 22 without the new checks. The base model is hardly affected by the new checks (at most 2 vetoes per seed, from the chart check). The fixed half B scores are identical to the previous measurement; the chart and widened event checks changed only half A. Training took 27.33 minutes on one H200 including downloads; scoring the adapter took 47.1 to 57.1 minutes per seed and the base model 18.3 to 19.6 minutes, in parallel jobs. Conditions: LoRA r16/alpha32; two SFT epochs; lr 0.0001; effective batch size 16; max length 4096; fixed six-sample agreement at temperature 0.7 and threshold 0.85; inference seeds 0, 1, 2.

## How to reproduce

```bash
bash ft_tool_use/train_ehrsql_candidate.sh
bash ft_tool_use/eval_ehrsql_candidate.sh
```

The evaluation entry point accepts the base Hub ID or published adapter Hub ID, the inference seed, and an optional scratch output path. It uses pinned public EHRSQL validation sources with checksum validation and the original inference configuration. The default is the [published adapter](https://huggingface.co/Akisayo/halo-ehrsql-null2-lora). An independent retraining of the same recipe reached 66.2 on full validation with the event check alone, against 67.0 for the published adapter; replaying the value check on the retrained adapter gives 74.6. See the [training data](https://huggingface.co/datasets/Akisayo/halo-ehrsql-null2-training-data), [public writeup](https://huggingface.co/spaces/Akisayo/halo-ehrsql-2026-writeup), and evaluation artifacts for all matched results.

## What it builds on

EHRSQL 2024, public MIMIC-IV Clinical Database Demo v2.2, Qwen3-4B-Instruct-2507, HuggingFaceH4/ultrachat_200k, and Halo supervised fine-tuning. See source links and licenses in the model/data cards.

## Limits

The headline numbers come from one published adapter across three inference seeds. It is a development benchmark, not clinical validation. Validation is used for overlap filtering and threshold calibration on A, and the event, value and chart checks were written after reading validation errors from both halves, so the validation scores are likely higher than what new data would give. The value and chart checks rely on how EHRSQL writes unanswerable questions and may not carry over to other data. The official EHRSQL test split was not accessed. Agreement increases generation time and can abstain on answerable questions or miss correlated errors. Reproduction. Retraining with the submission command at its default seed (42) on one H100 PCIe gave 81.17 on full validation (inference seed 0, same four checks; published adapter, same seed: 80.74). Two retrainings with other training seeds gave 76.10 (seed 1) and 79.45 (seed 2). The training-seed spread of this recipe is therefore at least five points, and the published adapter sits in the upper part of it; the mean of the three retrainings is 78.91. The headline figures describe the one published adapter, not the expected score of a new training run.

## Acknowledgment

- Rules read and accepted by: @SayokoAkiike, 2026-12-02
- Public announcement: https://x.com/Akisayo345/status/2129554328612708639
