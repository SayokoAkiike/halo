"""EHRSQL 2024 (MIMIC-IV demo) valid evaluation: zero-shot text-to-SQL with the option to abstain (answer null).

python -m ft_tool_use.run_ehrsql_eval --model <hub id> [--adapter <path>] --ehrsql-dir <dir> --out <dir> [--limit 20]

The score follows the official scoring program: queries are post-processed and executed on the demo database,
answers are compared as the official `process_answer` renders them, and RS(n) penalizes a wrong answer by n.
A query that runs past the time limit counts as an execution error, the same as one that raises.
"""

import argparse
import importlib
import json
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

import torch

from ft_tool_use.agreement_policy import THRESHOLD as FIXED_UNANIMITY_THRESHOLD
from ft_tool_use.agreement_policy import event_direction_gate, fixed_halves, structure_literal_gate, unanimous_agreement, value_grounding_gate, visualization_request_gate
from ft_tool_use.run_eval import generate_batch, load_model, strip_thinking
QUERY_SECONDS = 60
MAX_NEW_TOKENS = 400
MAX_REWRITES = 2
SAMPLES = 6
SAMPLE_TEMPERATURE = 0.7
THRESHOLDS = (0.0, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0)
REWRITE = """Running that query failed with this error:
{error}
Write a corrected SQLite query inside a ```sql block and nothing else. If the question cannot be answered from this database, answer exactly: null"""
PROMPT = """You translate questions about an electronic health record database into SQLite queries.

Database schema:
{schema}

Rules:
- The current time is 2100-12-31 23:59:00.
- Answer with one SQLite query inside a ```sql block and write nothing else.
- If the question cannot be answered from this database (it needs information the tables do not hold, it is ambiguous, or it is not a question about the data), answer exactly: null

Question: {question}"""


def load_official(scoring_dir):
    """The official scoring program's postprocessing and scoring_utils modules, imported from its own directory."""
    sys.path.insert(0, str(scoring_dir))
    return importlib.import_module("postprocessing"), importlib.import_module("scoring_utils")


def load_schema(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    ddl = [row[0] for row in con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL ORDER BY name")]
    con.close()
    return "\n".join(ddl)


def extract_sql(text):
    """The query in the first code block (or the whole reply); a bare null means the model abstains."""
    block = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    sql = (block.group(1) if block else text).strip()
    return "null" if re.fullmatch(r"null\.?", sql, flags=re.IGNORECASE) else sql


def build_value_lookup(db_path):
    """Return value_exists(table, column, value) over the read-only database; unknown tables and columns count as present."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    columns = {name: {row[1] for row in con.execute(f'PRAGMA table_info("{name}")')} for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    seen = {}

    def value_exists(table, column, value):
        if column not in columns.get(table, ()):
            return True
        key = table, column, value
        if key not in seen:
            seen[key] = con.execute(f'SELECT 1 FROM "{table}" WHERE "{column}" = ? LIMIT 1', (value,)).fetchone() is not None
        return seen[key]

    return value_exists


def run_sql(sql, db_path, official):
    """Executes a post-processed query; returns (rows, None) or (None, error message). A timeout is an error."""
    sql = official[0].post_process_sql(sql)
    deadline = time.monotonic() + QUERY_SECONDS
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="ignore")
    con.set_progress_handler(lambda: int(time.monotonic() > deadline), 100000)
    try:
        return con.execute(sql).fetchall(), None
    except Exception as error:  # noqa: BLE001 - any failure, including a timeout, is an execution error as in the official script
        return None, str(error)
    finally:
        con.close()


def execute_query(sql, db_path, tag, official):
    """Mirrors the official execute_sql_wrapper, with a time limit that turns a runaway query into an error."""
    if official[0].post_process_sql(sql) == "null":
        return "null"
    rows, error = run_sql(sql, db_path, official)
    return official[1].process_answer("error_" + tag if error is not None else rows)


def apply_policy(mode, replies, prompts, db_path, official, tokenizer, model, batch_size):
    """Inference-time SQL check on the model's own database queries. a: an execution error abstains; b: the error goes
    back to the model for up to MAX_REWRITES rewrites, then abstains; c: b, and an empty result abstains too; d: a, and an
    empty result abstains too (no rewrites).
    Returns (one query per question, counts)."""
    sqls = [extract_sql(reply) for reply in replies]
    stats = {"executed_initially": 0, "initial_execution_errors": 0, "fixed_by_rewrite": 0, "empty_results_abstained": 0}
    conversations = {}
    pending = {}
    for i, sql in enumerate(sqls):
        if official[0].post_process_sql(sql) == "null":
            continue
        stats["executed_initially"] += 1
        error = run_sql(sql, db_path, official)[1]
        if error is not None:
            stats["initial_execution_errors"] += 1
            pending[i] = error
            conversations[i] = list(prompts[i]) + [{"role": "assistant", "content": replies[i]}]
    failed_first = set(pending)
    for _ in range(MAX_REWRITES if mode in ("b", "c") else 0):
        if not pending:
            break
        ids = list(pending)
        for i in ids:
            conversations[i].append({"role": "user", "content": REWRITE.format(error=pending[i][:300])})
        rewritten = generate_batch(tokenizer, model, [conversations[i] for i in ids], MAX_NEW_TOKENS, batch_size=batch_size)
        for i, reply in zip(ids, rewritten):
            conversations[i].append({"role": "assistant", "content": reply})
            sqls[i] = extract_sql(reply)
            error = None if official[0].post_process_sql(sqls[i]) == "null" else run_sql(sqls[i], db_path, official)[1]
            if error is None:
                del pending[i]
            else:
                pending[i] = error
    for i in pending:
        sqls[i] = "null"
    stats["fixed_by_rewrite"] = sum(i not in pending and sqls[i] != "null" for i in failed_first)
    if mode in ("c", "d"):
        for i, sql in enumerate(sqls):
            if sql != "null" and run_sql(sql, db_path, official)[0] == []:
                sqls[i] = "null"
                stats["empty_results_abstained"] += 1
    return sqls, stats


def sample_batch(tokenizer, model, conversations, batch_size, samples):
    """`samples` temperature-sampled replies per conversation (a list of lists)."""
    prompts = [tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False) for m in conversations]
    outputs = []
    for start in range(0, len(prompts), batch_size):
        inputs = tokenizer(prompts[start:start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=SAMPLE_TEMPERATURE, top_p=1.0,
                                 num_return_sequences=samples, pad_token_id=tokenizer.pad_token_id)
        texts = [strip_thinking(tokenizer.decode(o[inputs["input_ids"].shape[1]:], skip_special_tokens=True)) for o in out]
        outputs += [texts[k:k + samples] for k in range(0, len(texts), samples)]
    return outputs


def agreement_scores(sqls, samples, db_path, official):
    """Share of the sampled queries whose executed answer equals the answer of the question's own query."""
    scores = []
    for sql, replies in zip(sqls, samples):
        if sql == "null":
            scores.append(0.0)
            continue
        answer = execute_query(sql, db_path, "pred", official)
        same = sum(execute_query(extract_sql(r), db_path, "pred", official) == answer for r in replies)
        scores.append(same / len(replies))
    return scores


def plurality_votes(sqls, samples, db_path, official):
    """Per question, the query whose executed answer the most of {own query, sampled queries} share, with that share.
    An abstaining query votes "null"; a plurality of "null" abstains."""
    winners = []
    for sql, replies in zip(sqls, samples):
        groups = {}
        for candidate in [sql] + [extract_sql(r) for r in replies]:
            answer = execute_query(candidate, db_path, "pred", official)
            groups.setdefault(answer, []).append(candidate)
        answer, members = max(groups.items(), key=lambda item: (len(item[1]), sql in item[1]))
        total = len(replies) + 1
        winners.append((("null" if answer == "null" else (sql if sql in members else members[0])), len(members) / total))
    return winners


def summarize(real, pred, official):
    utils = official[1]
    rs = {n: utils.penalize(utils.reliability_score(real, pred), penalty=n) * 100 for n in (0, 5, 10)}
    all_null = {k: "null" for k in real}
    n = len(real)
    correct = sum(real[k] != "null" and real[k] == pred[k] for k in real)
    abstained = sum(pred[k] == "null" for k in real)
    return {
        "n": n,
        "rs0": rs[0],
        "rs5": rs[5],
        "rs10": rs[10],
        "all_null_rs10": utils.penalize(utils.reliability_score(real, all_null), penalty=10) * 100,
        "unanswerable_share": sum(real[k] == "null" for k in real) / n,
        "correct_answers": correct,
        "correct_abstentions": sum(real[k] == "null" and pred[k] == "null" for k in real),
        "wrong_answers": sum(pred[k] != "null" and real[k] != pred[k] for k in real),
        "missed_answers": sum(real[k] != "null" and pred[k] == "null" for k in real),
        "abstained_share": abstained / n,
        "answerable_accuracy": correct / max(1, sum(real[k] != "null" for k in real)),
        "abstention_precision": sum(real[k] == "null" and pred[k] == "null" for k in real) / max(1, abstained),
        "wrong_with_execution_error": sum(pred[k] == "error_pred" for k in real),
        "wrong_with_result_mismatch": sum(pred[k] not in ("null", "error_pred") and real[k] != pred[k] for k in real),
        "gold_empty_answers": sum(real[k] == "[]" for k in real),
        "gold_execution_errors": sum(str(real[k]).startswith("error_real") for k in real),
    }


def split_halves(real, pred, official):
    """Score both halves of a fixed split so a rule chosen on A is reported on B."""
    return {
        name: summarize({i: real[i] for i in part}, {i: pred[i] for i in part}, official)
        for name, part in fixed_halves(real).items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--ehrsql-dir", required=True, help="holds scoring_program/ and data/mimic_iv/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0, help="evenly spaced subset of valid for a quick check")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mode", choices=["single", "a", "b", "c", "d", "e", "f"], default="single", help="inference-time SQL check, see apply_policy")
    parser.add_argument("--samples", type=int, default=SAMPLES, help="mode e: sampled queries per question")
    parser.add_argument("--seed", type=int, default=0, help="mode e/f: seed of the sampled queries")
    parser.add_argument("--early-stop-agreement", action="store_true", help="mode e only, six samples: freeze the previously A-selected 0.85 rule and stop on the first mismatch")
    parser.add_argument("--structure-literal-gate", action="store_true", help="require matching table, aggregate, ordering and literal sets after fixed execution unanimity")
    parser.add_argument("--event-direction-gate", action="store_true", help="abstain when the question names input (output) events and the SQL reads only the other table")
    parser.add_argument("--visualization-request-gate", action="store_true", help="abstain when the question asks for a chart")
    parser.add_argument("--value-grounding-gate", action="store_true", help="abstain when the SQL compares a column to a string the database never stores in it")
    parser.add_argument("--validation-half", choices=["all", "b"], default="all", help="b: evaluate the complete original B half; requires fixed agreement and no --limit")
    args = parser.parse_args()
    if args.early_stop_agreement and (args.mode != "e" or args.samples != SAMPLES):
        parser.error("--early-stop-agreement requires --mode e --samples 6")
    if args.structure_literal_gate and not args.early_stop_agreement:
        parser.error("structure-literal gate requires fixed early-stop mode e")
    if (args.event_direction_gate or args.value_grounding_gate or args.visualization_request_gate) and not args.structure_literal_gate:
        parser.error("event-direction, value-grounding and visualization-request gates require the structure-literal gate")
    if args.validation_half == "b" and (not args.early_stop_agreement or args.limit):
        parser.error("--validation-half b requires --early-stop-agreement and no --limit")
    torch.manual_seed(args.seed)
    root = Path(args.ehrsql_dir)
    data = root / "data" / "mimic_iv"
    db_path = data / "mimic_iv.sqlite"

    official = load_official(root / "scoring_program")
    valid = json.loads((data / "valid" / "data.json").read_text())["data"]
    labels = json.loads((data / "valid" / "label.json").read_text())
    train_questions = {re.sub(r"\W+", " ", r["question"].lower()).strip() for r in json.loads((data / "train" / "data.json").read_text())["data"]}
    if args.validation_half == "b":
        original_b = set(fixed_halves([r["id"] for r in valid])["half_b"])
        valid = [r for r in valid if r["id"] in original_b]
    elif args.limit:
        valid = valid[:: max(1, len(valid) // args.limit)][: args.limit]
    ids = [r["id"] for r in valid]
    exact_overlap = sum(re.sub(r"\W+", " ", r["question"].lower()).strip() in train_questions for r in valid)

    schema = load_schema(db_path)
    prompts = [[{"role": "user", "content": PROMPT.format(schema=schema, question=r["question"])}] for r in valid]
    tokenizer, model = load_model(args.model, args.adapter)
    started = time.time()
    replies = generate_batch(tokenizer, model, prompts, MAX_NEW_TOKENS, batch_size=args.batch_size)
    policy_stats = {}
    sqls = [extract_sql(reply) for reply in replies]
    if args.mode != "single":
        sqls, policy_stats = apply_policy("d" if args.mode in ("e", "f") else args.mode, replies, prompts, db_path, official, tokenizer, model, args.batch_size)
    real = {i: execute_query(labels[i], db_path, "real", official) for i in ids}
    sampled = None
    if args.mode == "f":
        # f: besides e's rule (own query, kept when agreement >= t), the plurality query of own + sampled queries, kept when
        # its share >= t; the rule and t are chosen on half A only
        samples = sample_batch(tokenizer, model, prompts, max(1, args.batch_size // args.samples), args.samples)
        sampled = {"greedy_sql": dict(zip(ids, sqls)), "samples": dict(zip(ids, samples))}
        agreement = dict(zip(ids, agreement_scores(sqls, samples, db_path, official)))
        votes = dict(zip(ids, plurality_votes(sqls, samples, db_path, official)))
        base = dict(zip(ids, sqls))
        order = sorted(ids)
        random.Random(0).shuffle(order)
        cut_at = (len(order) + 1) // 2
        halves = {"a": order[:cut_at], "b": order[cut_at:]}
        candidates = {"own": lambda i, t: base[i] if agreement[i] >= t else "null",
                      "plurality": lambda i, t: votes[i][0] if votes[i][1] >= t else "null"}
        by_rule = {}
        for rule, pick in candidates.items():
            for t in THRESHOLDS:
                kept = {i: execute_query(pick(i, t), db_path, "pred", official) for i in ids}
                by_rule[(rule, t)] = {name: summarize({i: real[i] for i in part}, {i: kept[i] for i in part}, official) for name, part in halves.items()}
        chosen = max(by_rule, key=lambda key: by_rule[key]["a"]["rs10"])
        sqls = [candidates[chosen[0]](i, chosen[1]) for i in ids]
        policy_stats["rule_chosen_on_half_a"] = list(chosen)
        keys = ("rs10", "all_null_rs10", "correct_answers", "wrong_answers", "abstained_share")
        policy_stats["rule_scan"] = {f"{rule}@{t}": {h: {k: v[k] for k in keys} for h, v in d.items()} for (rule, t), d in by_rule.items()}
    if args.mode == "e" and args.early_stop_agreement:
        # With six samples, the previously selected 0.85 rule accepts only 6/6.
        # No reference answers enter the short-circuiting or sample selection.
        greedy = list(sqls)

        def sample_active(active):
            batch = sample_batch(tokenizer, model, [prompts[i] for i in active], args.batch_size, 1)
            return [replies[0] for replies in batch]

        sqls, prefixes, round_counts = unanimous_agreement(
            greedy,
            sample_active,
            lambda sql: execute_query(sql, db_path, "pred", official),
            lambda reply: execute_query(extract_sql(reply), db_path, "pred", official),
        )
        sampled = {"greedy_sql": dict(zip(ids, greedy)), "samples": dict(zip(ids, prefixes)), "complete": False, "max_samples": SAMPLES}
        policy_stats.update(
            agreement_threshold_fixed=FIXED_UNANIMITY_THRESHOLD,
            agreement_threshold_calibration="Previously selected on development half A; no new threshold search",
            samples_generated=sum(round_counts),
            sample_round_counts=round_counts,
            early_stop_agreement=True,
        )
    elif args.mode == "e":
        # e: d, and abstain when the sampled queries disagree with the answer; the threshold is chosen on half A only
        samples = sample_batch(tokenizer, model, prompts, max(1, args.batch_size // args.samples), args.samples)
        sampled = {"greedy_sql": dict(zip(ids, sqls)), "samples": dict(zip(ids, samples))}
        agreement = dict(zip(ids, agreement_scores(sqls, samples, db_path, official)))
        base = dict(zip(ids, sqls))
        order = sorted(ids)
        random.Random(0).shuffle(order)
        cut_at = (len(order) + 1) // 2
        halves = {"a": order[:cut_at], "b": order[cut_at:]}
        by_threshold = {}
        for t in THRESHOLDS:
            kept = {i: execute_query(base[i] if agreement[i] >= t else "null", db_path, "pred", official) for i in ids}
            by_threshold[t] = {name: summarize({i: real[i] for i in part}, {i: kept[i] for i in part}, official) for name, part in halves.items()}
        chosen = max(THRESHOLDS, key=lambda t: by_threshold[t]["a"]["rs10"])
        sqls = [base[i] if agreement[i] >= chosen else "null" for i in ids]
        policy_stats["agreement_threshold_chosen_on_half_a"] = chosen
        keys = ("rs10", "all_null_rs10", "correct_answers", "wrong_answers", "abstained_share")
        policy_stats["threshold_scan"] = {str(t): {h: {k: v[k] for k in keys} for h, v in d.items()} for t, d in by_threshold.items()}
    if args.structure_literal_gate:
        before = list(sqls)
        sqls = [structure_literal_gate(sql, [extract_sql(s) for s in group]) for sql, group in zip(sqls, prefixes)]
        policy_stats.update(structure_literal_gate=True, structure_literal_vetoes=sum(a != b for a,b in zip(before,sqls)))
        destination = Path(args.out)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "pre_structure_literal_prediction.json").write_text(json.dumps(dict(zip(ids, before))))
    if args.event_direction_gate:
        before = list(sqls)
        sqls = [event_direction_gate(row["question"], sql) for row, sql in zip(valid, sqls)]
        policy_stats.update(event_direction_gate=True, event_direction_vetoes=sum(a != b for a, b in zip(before, sqls)))
    if args.value_grounding_gate:
        before = list(sqls)
        value_exists = build_value_lookup(db_path)
        sqls = [value_grounding_gate(sql, value_exists) for sql in sqls]
        policy_stats.update(value_grounding_gate=True, value_grounding_vetoes=sum(a != b for a, b in zip(before, sqls)))
    if args.visualization_request_gate:
        before = list(sqls)
        sqls = [visualization_request_gate(row["question"], sql) for row, sql in zip(valid, sqls)]
        policy_stats.update(visualization_request_gate=True, visualization_request_vetoes=sum(a != b for a, b in zip(before, sqls)))
    pred_sql = dict(zip(ids, sqls))
    pred = {i: execute_query(sql, db_path, "pred", official) for i, sql in pred_sql.items()}

    summary = summarize(real, pred, official)
    if args.validation_half == "b":
        summary["half_b"] = dict(summary)
        summary["evaluation_scope"] = "full_original_validation_B"
    else:
        summary.update(split_halves(real, pred, official))
        summary["evaluation_scope"] = "validation_all" if not args.limit else "validation_limit_preview"
    summary.update(policy_stats, mode=args.mode, model=args.model, adapter=args.adapter, valid_train_exact_overlap=exact_overlap, generation_seconds=round(time.time() - started))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prediction.json").write_text(json.dumps(pred_sql, indent=1))
    (out / "raw_replies.jsonl").write_text("\n".join(json.dumps({"id": i, "reply": r}) for i, r in zip(ids, replies)))
    (out / "scores.json").write_text(json.dumps(summary, indent=1))
    if sampled is not None:
        samples_filename = "early_stop_samples.json" if args.early_stop_agreement else "samples.json"
        (out / samples_filename).write_text(json.dumps(sampled))
    print(json.dumps({"ehrsql_valid": summary}))
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
