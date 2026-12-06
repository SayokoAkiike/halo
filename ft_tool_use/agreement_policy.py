"""Short-circuit execution-result unanimity for a preselected agreement rule."""

import random

SAMPLES = 6
THRESHOLD = 0.85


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
