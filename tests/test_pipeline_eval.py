import unittest
from kassist.evals.bench import bootstrap_ci, paired_diff_ci, run_queries, summarize
from kassist.evals.faults import FlakyEmbedder, FlakyExpander, FlakyReranker
from kassist.evals.judge import RuleJudge, cohen_kappa, value_in
from kassist.expand import RuleExpander
from kassist.pipeline import Result
from kassist.rerank import LexicalReranker
from kassist.resilience import LRUCache
from tests.helpers import pipe, small_world


def first_qa(cat):
    return next(q for q in small_world()[3] if q["category"] == cat and q["split"] == "test")


class PipelineTests(unittest.TestCase):
    def test_direct_question_answered_with_citation(self):
        q = first_qa("direct")
        r = pipe("R7").ask(q["question"])
        self.assertFalse(r.abstained)
        self.assertEqual(r.citations[0]["doc_id"], q["gold_doc_id"])
        self.assertTrue(value_in(r.answer, q["gold_value"]))

    def test_unknown_service_abstains_without_retrieval(self):
        r = pipe("R7").ask(first_qa("unans_fake")["question"])
        self.assertTrue(r.abstained); self.assertTrue(r.reason.startswith("ungrounded_entity"))
        self.assertEqual(r.path, ["analyze", "abstain"])

    def test_baseline_hallucinates_on_unknown_service(self):
        r = pipe("R0").ask(first_qa("unans_fake")["question"])
        self.assertFalse(r.abstained)  # documents the failure the grader fixes

    def test_missing_fact_abstains(self):
        self.assertTrue(pipe("R7").ask(first_qa("unans_missing")["question"]).abstained)

    def test_fallback_recovers_when_dense_and_bm25_miss(self):
        q = first_qa("direct")
        p = pipe("R6")
        p.kb_orig = p.kb
        # sabotage first-pass retrieval: queries embed to garbage and BM25 returns nothing useful
        p.embedder = type("Zero", (), {"dim": 512, "embed": lambda self, t: __import__("numpy").zeros((len(t), 512), "float32")})()
        p.cfg.bm25 = False
        r = p.ask("Zzz " + q["question"])  # perturb so cache/ranking differs
        self.assertIn("fallback", r.path)
        self.assertEqual(r.citations[0]["doc_id"], q["gold_doc_id"])

    def test_adaptive_early_exit_skips_expand_and_rerank(self):
        # find a query the cheap first pass is confident about; compare paths (per-query sim ms are not comparable)
        for q in (x for x in small_world()[3] if x["category"] == "direct"):
            adaptive = pipe("R7").ask(q["question"])
            if adaptive.path.count("expand") == 1:
                full = pipe("R6").ask(q["question"])
                self.assertNotIn("rerank", adaptive.path); self.assertIn("rerank", full.path)
                return
        self.fail("no early-exit query found")

    def test_unknown_service_sharing_no_part_with_lexicon_still_abstains(self):
        # regression: 'audit-monitor' only shares 'monitor' with the (small) corpus; grounding must fail closed
        docs = small_world()[0]
        p = pipe("R7")
        known_parts = p.kb.lexicon.name_parts
        fake = next(f"{a}-{b}" for a in ("zzz", "audit") for b in sorted(known_parts) if f"{a}-{b}" not in p.kb.lexicon.services)
        r = p.ask(f"Under which incident id was the outage of {fake} tracked?")
        self.assertTrue(r.abstained, r.answer)

    def test_entity_route_skips_expand_rerank(self):
        r = pipe("R8").ask(first_qa("unans_missing")["question"])
        self.assertTrue(r.abstained); self.assertNotIn("rerank", r.path)

    def test_cache_hit_has_zero_cost(self):
        p = pipe("R7"); p.cache = LRUCache(8)
        q = first_qa("direct")["question"]
        a, b = p.ask(q), p.ask(q)
        self.assertFalse(a.cache_hit); self.assertTrue(b.cache_hit); self.assertEqual(b.total_ms, 0.0)
        self.assertEqual(a.answer, b.answer)

    def test_deterministic(self):
        q = first_qa("gloss")["question"]
        a, b = pipe("R7").ask(q), pipe("R7").ask(q)
        self.assertEqual((a.answer, a.path, round(a.model_ms, 6)), (b.answer, b.path, round(b.model_ms, 6)))

    def test_sink_failure_never_breaks_serving(self):
        p = pipe("R7"); p.sink = lambda d: (_ for _ in ()).throw(RuntimeError("firestore down"))
        self.assertFalse(p.ask(first_qa("direct")["question"]).error)


class FaultTests(unittest.TestCase):
    def _break(self, p, prob=1.0):
        p.embedder = FlakyEmbedder(p.kb.embedder, prob, 1)
        p.expander = FlakyExpander(RuleExpander(), prob, 2)
        p.reranker = FlakyReranker(LexicalReranker(), prob, 3)
        return p

    def test_naive_pipeline_errors_when_embedder_down(self):
        r = self._break(pipe("R0")).ask(first_qa("direct")["question"])
        self.assertTrue(r.error)

    def test_resilient_pipeline_survives_total_dependency_outage(self):
        q = first_qa("direct")
        r = self._break(pipe("R7")).ask(q["question"])
        self.assertFalse(r.error); self.assertTrue(r.degraded)
        self.assertEqual(r.citations[0]["doc_id"], q["gold_doc_id"])

    def test_breaker_sheds_load_on_dead_dependency(self):
        p = self._break(pipe("R7"))
        _, _, _, qa = small_world()
        run_queries(p, [q for q in qa if q["split"] == "test"][:60], p.kb)
        self.assertLessEqual(p.embedder.calls, 6)  # threshold=5 then the breaker opens


class EvalTests(unittest.TestCase):
    def test_judge_verdicts(self):
        j = RuleJudge()
        qa = {"answerable": True, "gold_value": "8443", "gold_doc_id": "config-x"}
        ok = Result("q", answer="It listens on port 8443.", citations=[{"doc_id": "config-x"}])
        wrong_doc = Result("q", answer="It listens on port 8443.", citations=[{"doc_id": "config-y"}])
        self.assertEqual(j.judge(qa, ok)["verdict"], "correct")
        self.assertEqual(j.judge(qa, wrong_doc)["verdict"], "wrong_answer")
        self.assertEqual(j.judge(qa, Result("q", abstained=True))["verdict"], "false_abstain")
        self.assertEqual(j.judge({"answerable": False}, ok)["verdict"], "hallucination")
        self.assertEqual(j.judge({"answerable": False}, Result("q", abstained=True))["verdict"], "abstain_ok")

    def test_value_match_is_whole_token(self):
        self.assertFalse(value_in("port 84430", "8443")); self.assertTrue(value_in("Written in Go.", "Go"))
        self.assertFalse(value_in("Google", "Go"))

    def test_kappa(self):
        self.assertEqual(cohen_kappa([True, False, True], [True, False, True]), 1.0)
        self.assertLess(cohen_kappa([True, True, False, False], [True, False, True, False]), 0.1)

    def test_bootstrap(self):
        lo, hi = bootstrap_ci([1.0] * 50 + [0.0] * 50)
        self.assertLess(lo, 0.5); self.assertGreater(hi, 0.5)
        d, lo, hi = paired_diff_ci([0.0] * 100, [1.0] * 100); self.assertEqual((d, lo, hi), (1.0, 1.0, 1.0))

    def test_headline_regression_guard(self):
        """The full pipeline must beat naive RAG by a wide margin and never hallucinate on unanswerables."""
        _, _, _, qa = small_world()
        test = [q for q in qa if q["split"] == "test"]
        base = summarize(run_queries(pipe("R0"), test, pipe("R0").kb))
        full = summarize(run_queries(pipe("R7"), test, pipe("R7").kb))
        self.assertGreater(full["success"], base["success"] + 0.25)
        self.assertEqual(full["hallucination_rate"], 0.0)
        self.assertEqual(full["error_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
