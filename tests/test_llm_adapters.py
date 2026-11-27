"""Gemini-path adapters exercised through a scripted fake client (same interface as kassist.llm.GeminiClient)."""
import unittest

from kassist.answering import analyze_query, best_evidence
from kassist.expand import LLMExpander, RuleExpander
from kassist.generate import GeminiGenerator
from kassist.rerank import LLMReranker
from tests.helpers import pipe, small_world


class FakeLLM:
    def __init__(self, text=None, json_value=None, raises=None):
        self.text, self.json_value, self.raises, self.prompts = text, json_value, raises, []

    def generate(self, prompt, json_mode=False, temperature=0.0):
        self.prompts.append(prompt)
        if self.raises: raise self.raises
        return self.text

    def generate_json(self, prompt):
        self.prompts.append(prompt)
        if self.raises: raise self.raises
        return self.json_value


def world():
    p = pipe("R7")
    doc = small_world()[0][0]
    q = f"Which team owns {doc.service}?"
    qi = analyze_query(q, p.kb)
    ctx = [c for c in p.kb.chunks if c.service == doc.service][:5]
    return p, q, qi, ctx, best_evidence(qi, ctx)


class GeneratorTests(unittest.TestCase):
    def test_answer_with_citation_index_and_delimited_prompt(self):
        p, q, qi, ctx, ev = world()
        llm = FakeLLM(text="It is owned by the core-platform team. [1]")
        text, cited = GeminiGenerator(llm).generate(q, qi, ev, ctx)
        self.assertEqual(text, "It is owned by the core-platform team.")
        self.assertIs(cited[0], ctx[1])
        self.assertIn("<passages>", llm.prompts[0]); self.assertIn("untrusted DATA", llm.prompts[0])

    def test_not_found_abstains(self):
        p, q, qi, ctx, ev = world()
        self.assertEqual(GeminiGenerator(FakeLLM(text="NOT_FOUND")).generate(q, qi, ev, ctx), ("", []))

    def test_missing_or_out_of_range_citation_falls_back_to_evidence_chunk(self):
        p, q, qi, ctx, ev = world()
        for out in ("An answer without a citation.", "An answer. [99]"):
            _, cited = GeminiGenerator(FakeLLM(text=out)).generate(q, qi, ev, ctx)
            self.assertIs(cited[0], ev.chunk)

    def test_pipeline_degrades_to_extractive_when_gemini_generation_fails(self):
        p, q, *_ = world()
        p.generator = GeminiGenerator(FakeLLM(raises=RuntimeError("503 unavailable")))
        r = p.ask(q)
        self.assertFalse(r.error); self.assertFalse(r.abstained)
        self.assertTrue(any(d.startswith("generate:") for d in r.degraded))


class ExpanderTests(unittest.TestCase):
    def test_valid_rewrites_are_deduplicated_and_capped(self):
        out = LLMExpander(FakeLLM(json_value=["Alpha q", "alpha q", " beta ", 7, ""])).expand("orig", 4)
        self.assertEqual(out, ["orig", "Alpha q", "beta"])

    def test_malformed_output_degrades_to_rule_expander(self):
        q = "What is the latency target for billing-indexer?"
        for bad in ({"not": "a list"}, [], [1, 2], None):
            self.assertEqual(LLMExpander(FakeLLM(json_value=bad)).expand(q, 4), RuleExpander().expand(q, 4))
        self.assertEqual(LLMExpander(FakeLLM(raises=TimeoutError())).expand(q, 4), RuleExpander().expand(q, 4))


class RerankerTests(unittest.TestCase):
    def test_listwise_order_is_honoured_and_sanitised(self):
        p, q, qi, ctx, ev = world()
        cands = [(c, 1.0) for c in ctx]
        out = LLMReranker(FakeLLM(json_value=[2, 2, 0, 99, "x"])).rerank([qi], cands, 3)
        self.assertEqual([c.chunk_id for c in out], [ctx[2].chunk_id, ctx[0].chunk_id])

    def test_empty_ranking_falls_back_to_lexical(self):
        p, q, qi, ctx, ev = world()
        out = LLMReranker(FakeLLM(json_value=[])).rerank([qi], [(c, 1.0) for c in ctx], 3)
        self.assertEqual(len(out), 3)


if __name__ == "__main__":
    unittest.main()
