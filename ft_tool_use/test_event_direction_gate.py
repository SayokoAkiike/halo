import unittest

from ft_tool_use.agreement_policy import event_direction_gate

OUTPUT_SQL = "SELECT d_items.label FROM d_items WHERE d_items.itemid IN ( SELECT outputevents.itemid FROM outputevents )"
INPUT_SQL = OUTPUT_SQL.replace("outputevents", "inputevents")


class EventDirectionTests(unittest.TestCase):
    def test_vetoes_opposite_table_only(self):
        self.assertEqual(event_direction_gate("What are the top five input events in 2100?", OUTPUT_SQL), "null")
        self.assertEqual(event_direction_gate("What are the top five input events in 2100?", INPUT_SQL), INPUT_SQL)
        self.assertEqual(event_direction_gate("Top five output events?", INPUT_SQL), "null")
        self.assertEqual(event_direction_gate("Top five output events?", OUTPUT_SQL), OUTPUT_SQL)

    def test_plural_without_events_counts(self):
        self.assertEqual(event_direction_gate("Tell me the four most common inputs since 2100.", OUTPUT_SQL), "null")
        self.assertEqual(event_direction_gate("Tell me the four most common inputs since 2100.", INPUT_SQL), INPUT_SQL)
        self.assertEqual(event_direction_gate("Top outputs?", INPUT_SQL), "null")

    def test_leaves_unspecific_or_mixed_questions_alone(self):
        self.assertEqual(event_direction_gate("Top five events?", OUTPUT_SQL), OUTPUT_SQL)
        self.assertEqual(event_direction_gate("Input and output events?", OUTPUT_SQL), OUTPUT_SQL)
        self.assertEqual(event_direction_gate("Top five input events?", "null"), "null")

    def test_quoted_table_names_do_not_count(self):
        sql = "SELECT d_items.label FROM d_items WHERE d_items.label = 'from outputevents'"
        self.assertEqual(event_direction_gate("Top five input events?", sql), sql)


if __name__ == "__main__":
    unittest.main()
