"""SciFact metrics on calculated examples (requirement SF-01). Agreement with the official code: crosscheck_scifact_official.py."""

import unittest

from scifact_metrics import gold_from_claims, predictions_from_claims, scifact_metrics


GOLD = {
    "1": {"10": {"label": "SUPPORT", "rationales": [[0, 1], [4]]}},
    "2": {"20": {"label": "CONTRADICT", "rationales": [[2]]}, "21": {"label": "SUPPORT", "rationales": [[0]]}},
    "3": {},
}


class Metrics(unittest.TestCase):
    def test_calculated_example(self):
        predictions = {
            # Right label; first three sentences [5, 0, 1] contain rationale {0, 1}; sentences 0, 1 correct, 5 not.
            "1": {"10": {"label": "SUPPORT", "sentences": [5, 0, 1, 4]}},
            # Wrong label on 20 (selection still counts, label does not); 21 predicted NEI is ignored.
            "2": {"20": {"label": "SUPPORT", "sentences": [2]}, "21": {"label": "NOT_ENOUGH_INFO", "sentences": []}},
            # A false positive on a claim without evidence.
            "3": {"30": {"label": "CONTRADICT", "sentences": [1]}},
        }
        result = scifact_metrics(GOLD, predictions)
        # Abstract: retrieved 3 (10, 20, 30), relevant 3 (10, 20, 21); label-only correct 1, rationalized 1.
        self.assertEqual(result["abstract_label_only"]["precision"], 1 / 3)
        self.assertEqual(result["abstract_label_only"]["recall"], 1 / 3)
        self.assertEqual(result["abstract_rationalized"]["f1"], 1 / 3)
        # Sentences: retrieved 4 + 1 + 1 = 6; relevant 3 + 1 + 1 = 5.
        # Selection correct: 0, 1, 4 for doc 10 (both rationales complete) and 2 for doc 20 = 4.
        # Label correct: doc 10 only = 3.
        self.assertEqual(result["sentence_selection"]["precision"], 4 / 6)
        self.assertEqual(result["sentence_selection"]["recall"], 4 / 5)
        self.assertEqual(result["sentence_label"]["precision"], 3 / 6)
        self.assertEqual(result["sentence_label"]["recall"], 3 / 5)

    def test_rationale_beyond_three_sentences_counts_for_sentences_only(self):
        predictions = {"1": {"10": {"label": "SUPPORT", "sentences": [7, 8, 9, 4]}}}
        result = scifact_metrics(GOLD, predictions)
        self.assertEqual(result["abstract_label_only"]["precision"], 1.0)
        self.assertEqual(result["abstract_rationalized"]["precision"], 0.0)
        self.assertEqual(result["counts"]["sentence_selection"], 1)

    def test_partial_rationale_earns_nothing(self):
        result = scifact_metrics(GOLD, {"1": {"10": {"label": "SUPPORT", "sentences": [0]}}})
        self.assertEqual(result["counts"]["sentence_selection"], 0)
        self.assertEqual(result["counts"]["abstract_rationalized"], 0)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            scifact_metrics(GOLD, {"9": {}})
        with self.assertRaises(ValueError):
            scifact_metrics(GOLD, {"1": {"10": {"label": "MAYBE", "sentences": []}}})
        with self.assertRaises(ValueError):
            gold_from_claims([{"id": 1, "evidence": {"5": [{"sentences": [0], "label": "SUPPORT"},
                                                          {"sentences": [1], "label": "CONTRADICT"}]}}])

    def test_agent_rows_map_to_evaluator_labels(self):
        rows = [{"paper_id": "10", "label": "REFUTES", "evidence": [1]},
                {"paper_id": "11", "label": "NOT_ENOUGH_INFO", "evidence": []}]
        self.assertEqual(predictions_from_claims(rows), {"10": {"label": "CONTRADICT", "sentences": [1]},
                                                         "11": {"label": "NOT_ENOUGH_INFO", "sentences": []}})


if __name__ == "__main__":
    unittest.main()
