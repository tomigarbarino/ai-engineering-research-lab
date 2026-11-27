import csv
import json
import unittest

import run


class PolicyTest(unittest.TestCase):
    def test_split_identity_and_size(self):
        ids = [row["case_id"] for split in run.SPLITS for row in run.generate(split)]
        self.assertEqual(len(ids), 2400)
        self.assertEqual(len(set(ids)), 2400)

    def test_inclusive_acceptance_and_rejection(self):
        self.assertEqual(run.decide(.95, .25, .95), "accept")
        self.assertEqual(run.decide(.25, .25, .95), "reject")
        self.assertEqual(run.decide(.26, .25, .95), "review")

    def test_known_confusion_matrix(self):
        rows = [{"logit": x, "gold": y} for x, y in [(4, 0), (4, 1), (-4, 0), (-4, 1), (0, 0)]]
        result = run.evaluate(rows, 1, .25, .75)
        self.assertEqual([result[k] for k in ("fp", "fn", "tp", "tn", "review")], [1]*5)
        self.assertEqual(result["selective_risk"], .5)
        self.assertEqual(result["loss_per_case"], 1.5)
        self.assertIsNone(run.evaluate(rows, 1, 0, 1)["selective_risk"])

    def test_selected_policy_matches_release_decisions(self):
        with (run.ROOT / "test-decisions.csv").open(encoding="utf-8") as stream:
            decisions = list(csv.DictReader(stream))
        stats = json.loads((run.ROOT / "results.json").read_text(encoding="utf-8"))["selected"]
        fp = sum(d["decision"] == "accept" and d["gold"] == "0" for d in decisions)
        fn = sum(d["decision"] == "reject" and d["gold"] == "1" for d in decisions)
        review = sum(d["decision"] == "review" for d in decisions)
        self.assertEqual((len(decisions), fp, fn, review), (stats["n"], stats["fp"], stats["fn"], stats["review"]))


if __name__ == "__main__":
    unittest.main()
