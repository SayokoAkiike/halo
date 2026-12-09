import unittest

from ft_tool_use.agreement_policy import visualization_request_gate

SQL = "SELECT admissions.marital_status FROM admissions"


class VisualizationRequestTests(unittest.TestCase):
    def test_abstains_on_chart_requests(self):
        for question in ("Generate a pie chart of the top 10 diagnoses.", "Draw a bar graph of ages.", "Plot the admissions per year."):
            self.assertEqual(visualization_request_gate(question, SQL), "null")

    def test_keeps_ordinary_questions_and_nulls(self):
        self.assertEqual(visualization_request_gate("What is the distribution of marital statuses?", SQL), SQL)
        self.assertEqual(visualization_request_gate("How many chartevents rows for patient 10001?", SQL), SQL)
        self.assertEqual(visualization_request_gate("Draw a pie chart.", "null"), "null")


if __name__ == "__main__":
    unittest.main()
