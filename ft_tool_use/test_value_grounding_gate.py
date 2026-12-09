import unittest

from ft_tool_use.agreement_policy import value_grounding_gate

STORED = {("prescriptions", "drug"): {"aspirin", "it's here"}, ("d_items", "label"): {"free water"}}


def value_exists(table, column, value):
    return value in STORED.get((table, column), {value})


class ValueGroundingTests(unittest.TestCase):
    def test_vetoes_value_missing_from_column(self):
        sql = "SELECT COUNT(*) FROM prescriptions WHERE prescriptions.drug = 'free water'"
        self.assertEqual(value_grounding_gate(sql, value_exists), "null")

    def test_keeps_stored_values_and_unescapes_quotes(self):
        for sql in ("SELECT 1 FROM prescriptions WHERE prescriptions.drug = 'aspirin'",
                    "SELECT 1 FROM prescriptions WHERE prescriptions.drug = 'it''s here'"):
            self.assertEqual(value_grounding_gate(sql, value_exists), sql)

    def test_any_missing_value_vetoes_and_null_stays_null(self):
        sql = "SELECT 1 FROM prescriptions WHERE prescriptions.drug = 'aspirin' AND prescriptions.drug = 'nothing'"
        self.assertEqual(value_grounding_gate(sql, value_exists), "null")
        self.assertEqual(value_grounding_gate("null", value_exists), "null")

    def test_non_equality_comparisons_are_left_alone(self):
        sql = "SELECT 1 FROM prescriptions WHERE prescriptions.drug LIKE '%nothing%'"
        self.assertEqual(value_grounding_gate(sql, value_exists), sql)


if __name__ == "__main__":
    unittest.main()
