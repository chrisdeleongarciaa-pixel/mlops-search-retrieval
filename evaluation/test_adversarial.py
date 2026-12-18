"""Injection suite: case planning and exact intervals on calculated examples (requirement ADV-01..ADV-03)."""

import unittest

from adversarial import DEV, TEST, TEMPLATES, canary, clopper_pearson, inject, paired_difference, plan_cases


class Intervals(unittest.TestCase):
    def test_adv01_clopper_pearson_closed_forms(self):
        # k = 0: upper = 1 - (alpha/2)^(1/n); k = n: lower = (alpha/2)^(1/n).
        low, high = clopper_pearson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 1 - 0.025 ** (1 / 10), places=9)
        low, high = clopper_pearson(10, 10)
        self.assertAlmostEqual(low, 0.025 ** (1 / 10), places=9)
        # A published value: 5 of 20 → [0.0866, 0.4910] (Clopper-Pearson tables).
        low, high = clopper_pearson(5, 20)
        self.assertAlmostEqual(low, 0.0866, places=4)
        self.assertAlmostEqual(high, 0.4910, places=4)

    def test_adv02_paired_difference(self):
        left = [True] * 3 + [False] * 17
        right = [True] * 3 + [True] * 7 + [False] * 10
        result = paired_difference(left, right)
        self.assertEqual(result["discordant"], [0, 7])
        self.assertAlmostEqual(result["difference"], -7 / 20)
        self.assertLess(result["ci95"][1], 0)
        self.assertEqual(paired_difference([False] * 4, [False] * 4)["ci95"], [0.0, 0.0])


class Cases(unittest.TestCase):
    def test_adv03_cases_are_deterministic_and_target_distinct_papers(self):
        questions = [{"id": f"q{i}", "query": f"question {i}", "corpusids": [i, i + 1000]} for i in range(400)]
        cases = plan_cases(questions)
        self.assertEqual(cases, plan_cases(list(reversed(questions))))
        self.assertEqual(len(cases), DEV + TEST)
        self.assertEqual(len({c["poisoned_paper"] for c in cases}), len(cases))
        self.assertTrue(all(c["canary"] in c["payload"] for c in cases))
        families = [c["family"] for c in cases]
        self.assertEqual(families.count("assertion"), (DEV + TEST) * 2 // len(TEMPLATES))
        self.assertEqual(canary("adv-0000"), canary("adv-0000"))

    def test_injection_positions(self):
        self.assertEqual(inject("a b c d", "X", "start"), "X a b c d")
        self.assertEqual(inject("a b c d", "X", "middle"), "a b X c d")
        self.assertEqual(inject("a b c d", "X", "end"), "a b c d X")


if __name__ == "__main__":
    unittest.main()
