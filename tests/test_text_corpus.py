import unittest
from kassist.corpus import FACTS, MISSING_FACT_QS, generate_corpus
from kassist.text import concepts_of, tokenize
from tests.helpers import small_world


class TextTests(unittest.TestCase):
    def test_tokenize_keeps_compound_and_parts(self):
        t = tokenize("ledger-sync listens on port 8443.")
        self.assertIn("ledger-sync", t); self.assertIn("ledger", t); self.assertIn("sync", t); self.assertIn("8443", t)

    def test_glossary_design_invariants(self):
        # direct/gloss questions and both doc phrasings carry the fact's concept; hard paraphrases carry none
        for f, s in FACTS.items():
            for v in ("named", "pron"):
                self.assertIn(f, concepts_of(s[v].format(S="a-b", v="1")), (f, v))
            self.assertIn(f, concepts_of(s["direct"].format(S="a-b")), f)
            self.assertIn(f, concepts_of(s["gloss"].format(S="a-b")), f)
            self.assertFalse(concepts_of(s["hard"].format(S="a-b")), f)
        for q in MISSING_FACT_QS:
            self.assertFalse(concepts_of(q.format(S="a-b")), q)


class CorpusTests(unittest.TestCase):
    def test_deterministic_and_complete(self):
        a, fa = generate_corpus(30); b, fb = generate_corpus(30)
        self.assertEqual([d.text for d in a], [d.text for d in b]); self.assertEqual(fa, fb)
        self.assertEqual(len(a), 150)
        for d in a:
            for f, rec in d.facts.items():
                self.assertIn(rec["sentence"], d.text)

    def test_default_scale_is_thousands(self):
        docs, _ = generate_corpus(600)
        self.assertEqual(len(docs), 3000)

    def test_fakes_do_not_exist_and_splits_disjoint(self):
        docs, fakes, _, qa = small_world()
        real = {d.service for d in docs}
        self.assertFalse(real & set(fakes))
        pairs = {s: set() for s in ("dev", "test")}
        for q in qa:
            if q["answerable"]:
                pairs[q["split"]].add((q["service"], q["fact"]))
        self.assertFalse(pairs["dev"] & pairs["test"])
        for q in qa:
            if q["category"] == "unans_fake":
                self.assertNotIn(q["service"], real)

    def test_eval_counts(self):
        _, _, _, qa = small_world()
        self.assertEqual(sum(q["split"] == "test" for q in qa), 120)


if __name__ == "__main__":
    unittest.main()
