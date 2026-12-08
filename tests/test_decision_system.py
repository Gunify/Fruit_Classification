import unittest
from functions.decision_system import make_decision

class DecisionSystemTests(unittest.TestCase):
    def test_fresh_fruit_is_sell(self):
        self.assertEqual(make_decision("orange", "fresh")["decision"], "sell")

    def test_rotten_fruit_is_rejected(self):
        self.assertEqual(make_decision("watermelon", "rotten")["decision"], "reject")

    def test_unknown_is_manual_review(self):
        self.assertEqual(make_decision("unknown", "fresh")["decision"], "manual_review")

    def test_overripe_requires_inspection(self):
        self.assertEqual(make_decision("avocado", "overripe")["decision"], "inspect")

if __name__ == "__main__":
    unittest.main()
