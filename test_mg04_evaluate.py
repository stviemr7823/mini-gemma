"""Regression tests for MG04's independent synthetic evaluation harness."""
import unittest

from mg04_evaluate import CASES, evaluate, run, summarize


class MG04EvaluationTests(unittest.TestCase):
    @staticmethod
    def case(name):
        return next(c for c in CASES if c.name == name)

    def test_fixture_keys_are_consistent(self):
        self.assertEqual(len({c.name for c in CASES}), len(CASES))
        for c in CASES:
            keys = [x.key for x in c.facts]
            self.assertEqual(len(keys), len(set(keys)), c.name)
            self.assertTrue(set(c.required).issubset(keys), c.name)
            self.assertTrue(set(c.distractors).issubset(keys), c.name)
            self.assertFalse(set(c.required) & set(c.distractors), c.name)
            self.assertFalse(c.expect_empty and c.required, c.name)

    def test_cross_session_chain_recovers_two_more_memories(self):
        c = self.case("cross-session-family")
        self.assertEqual([evaluate(c, h)["required_found"] for h in (0, 1, 2)],
                         [1, 2, 3])

    def test_two_hops_increase_known_noise(self):
        c = self.case("violin-drift")
        self.assertEqual([evaluate(c, h)["known_noise"] for h in (0, 1, 2)],
                         [0, 1, 2])

    def test_session_neighbor_is_not_inherently_relevant(self):
        self.assertEqual(evaluate(self.case("session-meal"), 0)["required_found"], 1)
        self.assertEqual(evaluate(self.case("session-topic-drift"), 0)["known_noise"], 1)

    def test_corrections_and_date_guards(self):
        for name in ("dinner-strict-date", "corrected-meeting",
                     "date-blocks-association", "superseded-association"):
            self.assertEqual(evaluate(self.case(name), 2)["known_noise"], 0, name)
        self.assertTrue(evaluate(self.case("dinner-absent-date"), 2)["abstention_ok"])

    def test_missing_links_and_comprehensive_limit_remain_visible(self):
        self.assertEqual(evaluate(self.case("recital-rename"), 2)["required_found"], 1)
        self.assertEqual(evaluate(self.case("pronoun-without-hint"), 2)["required_found"], 0)
        self.assertEqual(evaluate(self.case("long-inventory"), 2)["required_found"], 8)

    def test_repeated_evaluations_are_identical(self):
        a, b = run(), run()
        self.assertEqual(a, b)
        self.assertEqual(summarize(a["runs"]["0"])["cases"], len(CASES))


if __name__ == "__main__":
    unittest.main()
