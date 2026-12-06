"""Scorers for tool-call answers and the fixed regression checks. Pure functions, no model or network access."""

import json
import re

TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def parse_tool_calls(text):
    """Returns the list of {"name", "arguments"} dicts found in text, or None if a call is malformed."""
    chunks = TOOL_CALL_TAG.findall(text)
    if not chunks:
        stripped = text.strip()
        chunks = [stripped] if stripped.startswith("{") and stripped.endswith("}") else []
    calls = []
    for chunk in chunks:
        try:
            call = json.loads(chunk)
        except json.JSONDecodeError:
            return None
        if not isinstance(call, dict) or "name" not in call or not isinstance(call.get("arguments", {}), dict):
            return None
        calls.append({"name": call["name"], "arguments": call.get("arguments", {})})
    return calls


def _norm(value):
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_norm(v) for v in value]
    return value


def score_tool_call(output, gold_calls):
    """gold_calls == [] means no tool should be called. Returns a dict of 0/1 flags."""
    calls = parse_tool_calls(output)
    valid = calls is not None
    calls = calls or []
    if not gold_calls:
        return {"valid_format": int(valid), "correct": int(valid and not calls)}
    name_ok = [c["name"] for c in calls] == [g["name"] for g in gold_calls]
    args_ok = name_ok and all(_norm(c["arguments"]) == _norm(g["arguments"]) for c, g in zip(calls, gold_calls))
    return {"valid_format": int(valid), "name_match": int(name_ok), "correct": int(args_ok)}


def last_number(text):
    found = NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None


def score_math(output, gold):
    value = last_number(output)
    return int(value is not None and abs(value - float(gold)) < 1e-6)


def score_choice(output, gold_letter):
    head = output.strip()[:40]
    match = re.search(r"\b([ABCD])\b", head)
    return int(bool(match) and match.group(1) == gold_letter)


def check_constraint(output, constraint):
    """constraint: {"type": ..., ...}. Each type is checkable without a model."""
    kind = constraint["type"]
    words = output.split()
    if kind == "min_words":
        return len(words) >= constraint["n"]
    if kind == "max_words":
        return len(words) <= constraint["n"]
    if kind == "all_lowercase":
        return output == output.lower()
    if kind == "no_commas":
        return "," not in output
    if kind == "contains":
        return constraint["text"].lower() in output.lower()
    if kind == "ends_with":
        return output.strip().endswith(constraint["text"])
    if kind == "bullets":
        return len(re.findall(r"^\s*[-*] ", output, re.MULTILINE)) == constraint["n"]
    if kind == "json":
        try:
            json.loads(output.strip().removeprefix("```json").removesuffix("```").strip())
        except json.JSONDecodeError:
            return False
        return True
    raise ValueError(f"unknown constraint type: {kind}")


def score_instruction_following(output, constraints):
    return int(all(check_constraint(output, c) for c in constraints))
