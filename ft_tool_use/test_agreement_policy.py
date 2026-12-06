import itertools
import random
import unittest

from ft_tool_use.agreement_policy import SAMPLES, fixed_halves, unanimous_agreement


class TestUnanimousAgreement(unittest.TestCase):
    def test_original_b_split_is_fixed_before_filtering(self):
        ids = [f"q{i:04d}" for i in range(1163)]
        original = sorted(ids)
        random.Random(0).shuffle(original)
        split = fixed_halves(reversed(ids))
        self.assertEqual(split["half_a"], original[:582])
        self.assertEqual(split["half_b"], original[582:])
        self.assertEqual(len(split["half_b"]), 581)
        self.assertEqual(set(split["half_a"]) & set(split["half_b"]), set())

    def test_equivalence_all_boolean_sequences_and_skip_null(self):
        sequences = list(itertools.product([False, True], repeat=SAMPLES))
        sqls = [str(i) for i in range(len(sequences))] + ["null"]
        calls = [0] * len(sqls)

        def sample_active(active):
            self.assertNotIn(len(sequences), active)
            replies = []
            for i in active:
                match = sequences[i][calls[i]]
                calls[i] += 1
                replies.append("same" if match else "different")
            return replies

        selected, sampled, counts = unanimous_agreement(sqls, sample_active, lambda _: "same", lambda reply: reply)
        expected = [sql if sum(seq) / SAMPLES >= 0.85 else "null" for sql, seq in zip(sqls, sequences)] + ["null"]
        self.assertEqual(selected, expected)
        self.assertEqual(calls[-1], 0)
        for i, seq in enumerate(sequences):
            expected_calls = next((j+1 for j, match in enumerate(seq) if not match), SAMPLES)
            self.assertEqual(calls[i], expected_calls)
            self.assertEqual(len(sampled[i]), expected_calls)
        self.assertEqual(sum(counts), sum(calls))

    def test_empty_survivors_stop_immediately(self):
        selected, sampled, counts = unanimous_agreement(["null", "Q"], lambda active: ["wrong"] * len(active), lambda _: "right", lambda reply: reply)
        self.assertEqual(selected, ["null", "null"])
        self.assertEqual(sampled, [[], ["wrong"]])
        self.assertEqual(counts, [1])

    def test_no_active_questions_skips_generation(self):
        selected, sampled, counts = unanimous_agreement(["null"], lambda _: self.fail("unexpected generation"), lambda _: self.fail("unexpected SQL"), lambda _: self.fail("unexpected reply"))
        self.assertEqual((selected, sampled, counts), (["null"], [[]], []))

    def test_reply_cardinality_mismatch_raises(self):
        with self.assertRaises(ValueError):
            unanimous_agreement(["Q"], lambda _: [], lambda _: "A", lambda reply: reply)

    def test_compare_execution_results_not_sql_text(self):
        selected, sampled, counts = unanimous_agreement(["SELECT x"], lambda _: ["SELECT y"], lambda _: "same_result", lambda _: "same_result")
        self.assertEqual(selected, ["SELECT x"])
        self.assertEqual(len(sampled[0]), SAMPLES)


if __name__ == "__main__":
    unittest.main()
