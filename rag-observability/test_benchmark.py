import unittest
from benchmark import ROOT, Index, assess, check_citation, ingest, run_query


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.sections = ingest(ROOT / "corpus")
        cls.index = Index(cls.docs, cls.sections, "section")

    def trace(self, q):
        return run_query(q, "bm25", self.index, self.sections, self.docs)

    def test_ingestion_offsets(self):
        self.assertEqual(len(self.sections), 19)
        for s in self.sections.values():
            self.assertEqual(self.docs[s.id.split("#")[0]][s.start:s.end], s.text)

    def test_cited_extraction_and_tampering(self):
        r = self.trace("Which ledger records observations at Ember?")
        self.assertTrue(r["quote_supported"])
        self.assertIn("dusk ledger", r["answer"])
        self.assertFalse(check_citation(r["answer"] + " invented", r["citation"], self.docs, self.sections))
        self.assertFalse(check_citation(r["answer"], {**r["citation"], "doc": "missing"}, self.docs, self.sections))

    def test_forged_section(self):
        r = self.trace("Which ledger records observations at Ember?")
        wrong_section = {**r["citation"], "section": "ember-handbook#access"}
        self.assertFalse(check_citation(r["answer"], wrong_section, self.docs, self.sections))

    def test_conflict_and_unanswerable(self):
        self.assertEqual(self.trace("How long is a Fjord telescope reservation?")["state"], "conflict")
        self.assertEqual(self.trace("Bananas?")["state"], "insufficient_evidence")

    def test_grounded_irrelevance(self):
        r = self.trace("Where are the Fjord telescope batteries kept?")
        q = {"target": "unknown"}
        self.assertTrue(r["quote_supported"])
        self.assertFalse(assess(q, r)["decision_correct"])

    def test_deterministic_ranking(self):
        other = Index(self.docs, dict(reversed(list(self.sections.items()))), "section")
        self.assertEqual(self.index.rank("book reservation", "bm25"), other.rank("book reservation", "bm25"))


if __name__ == "__main__":
    unittest.main()
