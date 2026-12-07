import unittest

from ft_tool_use.agreement_policy import structure_literal_gate


class StructureLiteralTests(unittest.TestCase):
    def test_accepts_matching_six_and_never_recovers(self):
        sql='SELECT count(*) FROM t WHERE id = 3'
        self.assertEqual(structure_literal_gate(sql,[sql]*6),sql)
        self.assertEqual(structure_literal_gate('null',[]),'null')
        self.assertEqual(structure_literal_gate(sql,[sql]*5+['SELECT count(*) FROM t WHERE id = 4']),'null')
        self.assertEqual(structure_literal_gate(sql,[sql]*5+['SELECT count(*) FROM other WHERE id = 3']),'null')
        with self.assertRaises(ValueError):
            structure_literal_gate(sql,[sql]*5)


if __name__=='__main__':
    unittest.main()
