import unittest
from unittest.mock import patch

from experiment import FIELDS, MODES, ROOT, execute, oracle, read_json, summarize


class WorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = read_json(ROOT / "tasks.json")

    def test_boundary_and_missing(self):
        self.assertEqual(oracle(None), "skip")
        for reads, expected in (([], "review"), ([12, 18], "pass"), ([6, 21], "hold"), ([12, 19], "review")):
            self.assertEqual(oracle({"min": 12, "max": 18, "reads": reads}), expected)

    def test_equivalence_and_budget(self):
        for task in self.tasks:
            for mode in MODES:
                run = execute(task, mode, "controlled")
                self.assertEqual(run["output"], task["gold"])
                self.assertLessEqual(sum(e["output_budget"] for e in run["events"]), 96)

    def test_routed_inactive_track_has_no_external_work(self):
        run = execute(self.tasks[-1], "routed", "controlled", "persistent")
        self.assertEqual(run["output"], self.tasks[-1]["gold"])
        self.assertEqual([e["fields"] for e in run["events"]], [["thermal"]])

    def test_partial_failure_is_not_complete(self):
        run = execute(self.tasks[0], "parallel", "controlled", "persistent")
        self.assertEqual(run["output"], {"thermal": "pass"})
        self.assertFalse(run["completed"])
        self.assertTrue(run["manual_queue"])
        self.assertEqual(sum(e["status"] == "error" for e in run["events"]), 2)

    def test_transient_recovers_once(self):
        for mode in MODES:
            run = execute(self.tasks[0], mode, "controlled", "transient")
            self.assertTrue(run["exact"])
            self.assertEqual(sum(e["status"] == "error" for e in run["events"]), 1)

    def test_shared_output_only_in_sequential(self):
        for mode in MODES:
            events = execute(self.tasks[0], mode, "controlled")["events"]
            self.assertEqual(any("Prior stage output" in e["prompt"] for e in events), mode == "sequential")

    def test_malformed_local_reply_is_counted(self):
        bad = {"response": '{"thermal":"typo"}', "eval_count": 8, "prompt_eval_count": 10}
        with patch("experiment.api", return_value=bad):
            run = execute(self.tasks[0], "single", "local")
        self.assertFalse(run["exact"])
        self.assertEqual(run["events"][0]["output_tokens"], 8)
        self.assertEqual(run["events"][0]["status"], "error")

    def test_checked_in_totals_reconcile_with_independent_scoring(self):
        for filename in ("controlled.json", "local.json"):
            data = read_json(ROOT / filename)
            tasks = {t["id"]: t for t in self.tasks}
            seen = set()
            for run in data["runs"]:
                key = (run["task"], run["mode"], run["fault"])
                self.assertNotIn(key, seen)
                seen.add(key)
                gold = tasks[run["task"]]["gold"]
                self.assertEqual(run["correct_fields"], sum(gold[f] == run["output"].get(f) for f in FIELDS))
                self.assertEqual(run["exact"], gold == run["output"])
            self.assertEqual(summarize(data["runs"]), data["summary"])


if __name__ == "__main__":
    unittest.main()
