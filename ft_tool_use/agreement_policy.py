"""Short-circuit execution-result unanimity for a preselected agreement rule."""

import random
import re

SAMPLES = 6
THRESHOLD = 0.85


def structural_signature(sql):
    """Coarse label-free table, aggregate, and ordering signatures."""
    sql = re.sub(r"'(?:''|[^'])*'", "'literal'", sql.lower())
    tables = frozenset(re.findall(r"\b(?:from|join)\s+([a-z_]\w*)", sql))
    aggregates = frozenset(re.findall(r"\b(?:count|sum|avg|min|max|total|group\s+by|having)\b", sql))
    ordering = frozenset(re.findall(r"\b(?:order\s+by|limit|offset|asc|desc)\b", sql))
    return tables, aggregates, ordering


def literal_signature(sql):
    """Case-insensitive quoted-string and standalone numeric literal sets."""
    strings = frozenset(s.lower() for s in re.findall(r"'(?:''|[^'])*'",sql))
    masked = re.sub(r"'(?:''|[^'])*'",' ',sql.lower())
    numbers = frozenset(re.findall(r'(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])',masked))
    return strings, numbers


def structure_literal_gate(sql, samples):
    """Never rescue or replace an answer rejected by execution unanimity."""
    if sql == 'null':
        return sql
    if len(samples) != SAMPLES:
        raise ValueError('accepted fixed e decision must have six samples')
    expected = structural_signature(sql), literal_signature(sql)
    return sql if all((structural_signature(s), literal_signature(s)) == expected for s in samples) else 'null'


def event_direction_gate(question, sql):
    """Abstain when the question names input (or output) events, or just inputs (outputs), but the SQL reads only the other table."""
    if sql == 'null':
        return sql
    terms = {name for name in ('input', 'output') if re.search(rf'\b{name}s?\b', question, re.I)}
    if len(terms) != 1:
        return sql
    stripped = re.sub(r"'(?:''|[^'])*'|--[^\n]*|/\*.*?\*/", " ", sql.lower(), flags=re.S)
    tables = {name for name in ('input', 'output') if re.search(rf'\b(?:from|join)\s+["`\[]?{name}events\b', stripped)}
    return 'null' if tables and terms.isdisjoint(tables) else sql


EQUALITY_LITERAL = re.compile(r"\b([a-z_]+)\.([a-z_]+)\s*=\s*'((?:''|[^'])*)'", re.I)


def value_grounding_gate(sql, value_exists):
    """Abstain when the SQL compares a column to a string that the database never stores in that column."""
    if sql == 'null':
        return sql
    for table, column, value in EQUALITY_LITERAL.findall(sql):
        if not value_exists(table.lower(), column.lower(), value.replace("''", "'")):
            return 'null'
    return sql


def fixed_halves(ids):
    """Return the original fixed Random(0) split for the supplied full ID list."""
    ids = sorted(ids)
    random.Random(0).shuffle(ids)
    cut = (len(ids) + 1) // 2
    return {"half_a": ids[:cut], "half_b": ids[cut:]}


def unanimous_agreement(sqls, sample_active, execute_greedy, execute_reply):
    """Evaluate fixed 6-of-6 agreement, retaining only non-null unanimous SQLs.

    sample_active receives the active question indices and returns one reply per index.
    Replies are sampled afresh per round; their RNG order may differ from a bulk run.
    """
    active = [i for i, sql in enumerate(sqls) if sql != "null"]
    expected = {i: execute_greedy(sqls[i]) for i in active}
    sampled = [[] for _ in sqls]
    round_counts = []
    for _ in range(SAMPLES):
        if not active:
            break
        round_counts.append(len(active))
        replies = sample_active(active)
        if len(replies) != len(active):
            raise ValueError("sample_active returned a different number of replies than active questions")
        survivors = []
        for i, reply in zip(active, replies):
            sampled[i].append(reply)
            if execute_reply(reply) == expected[i]:
                survivors.append(i)
        active = survivors
    accepted = set(active)
    selected = [sql if i in accepted else "null" for i, sql in enumerate(sqls)]
    return selected, sampled, round_counts


VISUALIZATION_REQUEST = re.compile(r"\b(?:pie|bar|line|scatter)\s+(?:chart|plot|graph)s?\b|\b(?:plot|histogram|visuali[sz]ation)\b", re.I)


def visualization_request_gate(question, sql):
    """Abstain when the question asks for a chart: a query result is not a picture."""
    return 'null' if sql != 'null' and VISUALIZATION_REQUEST.search(question) else sql
