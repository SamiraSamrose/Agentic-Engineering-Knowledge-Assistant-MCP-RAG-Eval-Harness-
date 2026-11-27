import json
import time
import unittest

from kassist.config import Settings
from kassist.llm import parse_json_lenient
from kassist.mcp_core import McpServer
from kassist.app import Assistant, production_config
from kassist.resilience import RetryBudget, StageTimeout, is_retryable, retry_call, run_with_timeout
from tests.helpers import pipe, small_world


class Http429(Exception):
    code = 429


class TimeoutAndRetryTests(unittest.TestCase):
    def test_run_with_timeout(self):
        self.assertEqual(run_with_timeout(lambda: 7, 1.0, "t"), 7)
        with self.assertRaises(StageTimeout):
            run_with_timeout(lambda: time.sleep(0.5), 0.05, "t")

    def test_function_own_timeout_error_is_not_a_stage_timeout(self):
        def boom():
            raise TimeoutError("upstream")
        with self.assertRaises(TimeoutError) as cm:
            run_with_timeout(boom, 1.0, "t")
        self.assertNotIsInstance(cm.exception, StageTimeout)

    def test_retry_once_on_429_with_jittered_sleep(self):
        calls, sleeps = [], []
        def flaky():
            calls.append(1)
            if len(calls) == 1:
                raise Http429()
            return "ok"
        out = retry_call(flaky, budget=RetryBudget(), max_retries=1, base_delay_s=0.2, sleep=sleeps.append)
        self.assertEqual((out, len(calls), len(sleeps)), ("ok", 2, 1))
        self.assertTrue(0.2 <= sleeps[0] <= 0.3)

    def test_no_retry_for_non_retryable_or_when_exhausted(self):
        with self.assertRaises(ValueError):
            retry_call(lambda: (_ for _ in ()).throw(ValueError("x")), budget=RetryBudget(), sleep=lambda s: None)
        n = []
        def always():
            n.append(1)
            raise Http429()
        with self.assertRaises(Http429):
            retry_call(always, budget=RetryBudget(), max_retries=1, sleep=lambda s: None)
        self.assertEqual(len(n), 2)  # one retry, then give up

    def test_retry_budget_caps_retry_volume(self):
        b = RetryBudget(ratio=0.10, min_retries=0)
        for _ in range(100):
            b.note_request()
        allowed = sum(b.allow_retry() for _ in range(50))
        self.assertEqual(allowed, 10)

    def test_is_retryable(self):
        self.assertTrue(is_retryable(Http429()))
        self.assertFalse(is_retryable(ValueError()))

    def test_parse_json_lenient(self):
        self.assertEqual(parse_json_lenient('```json\n["a"]\n```'), ["a"])
        self.assertEqual(parse_json_lenient('Sure: {"k": 1} done'), {"k": 1})
        with self.assertRaises(ValueError):
            parse_json_lenient("no json here")


class PipelineBudgetTests(unittest.TestCase):
    def _q(self, cat="direct"):
        return next(q for q in small_world()[3] if q["category"] == cat and q["split"] == "test")

    def test_slow_reranker_times_out_and_degrades(self):
        q = self._q()
        p = pipe("R6", resilient=True, enforce_timeouts=True, t_rerank=0.05)
        class Slow:
            def rerank(self, qis, cands, k):
                time.sleep(0.4); return [c for c, _ in cands][:k]
        p.reranker = Slow()
        r = p.ask(q["question"])
        self.assertFalse(r.error)
        self.assertTrue(any(d.startswith("rerank:StageTimeout") for d in r.degraded), r.degraded)
        self.assertEqual(r.citations[0]["doc_id"], q["gold_doc_id"])

    def test_request_deadline_cuts_over_to_abstain(self):
        r = pipe("R7", deadline_s=0.0).ask(self._q()["question"])
        self.assertTrue(r.abstained); self.assertEqual(r.reason, "deadline_exceeded"); self.assertEqual(r.path[-1], "abstain")

    def test_generator_failure_degrades_to_extractive_answer(self):
        q = self._q()
        p = pipe("R7")
        class Broken:
            def generate(self, *a): raise RuntimeError("vertex 500")
        p.generator = Broken()
        r = p.ask(q["question"])
        self.assertFalse(r.error); self.assertFalse(r.abstained)
        self.assertTrue(any(d.startswith("generate:RuntimeError") for d in r.degraded))
        self.assertEqual(r.citations[0]["doc_id"], q["gold_doc_id"])

    def test_non_resilient_generator_failure_surfaces_as_error(self):
        p = pipe("R0")
        class Broken:
            def generate(self, *a): raise RuntimeError("boom")
        p.generator = Broken()
        self.assertTrue(p.ask(self._q()["question"]).error)

    def test_fallback_node_without_entity_uses_keyword_rewrite_and_bm25(self):
        from kassist.answering import analyze_query
        from kassist.llm import RunContext
        p = pipe("R6")
        q = "What is the retry budget?"  # names no service: the fallback takes its keyword-rewrite + BM25 branch
        st = {"question": q, "ctx": RunContext(q), "qi": analyze_query(q, p.kb), "context": []}
        upd = p.n_fallback(st)
        self.assertTrue(upd["fallback_done"])
        self.assertIn(upd["route"], ("answer", "abstain"))
        self.assertEqual([c.name for c in st["ctx"].calls], ["rewrite"])  # one keyword-rewrite model call

    def test_live_mode_total_is_wall_clock(self):
        p = pipe("R7", simulate_model_latency=False)
        r = p.ask(self._q()["question"])
        self.assertAlmostEqual(r.total_ms, r.latency_ms, places=6)
        self.assertGreaterEqual(r.model_ms, 0.0)


class TransportHardeningTests(unittest.TestCase):
    def test_body_limit_and_token(self):
        p = pipe("R8")
        s = McpServer(Assistant(p.kb, p), auth_token="tok", max_body_bytes=200)
        big = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"pad": "x" * 500}}).encode()
        self.assertEqual(s.handle_http(big, {"x-mcp-token": "tok"})[0], 413)
        ok = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode()
        self.assertEqual(s.handle_http(ok, {"x-mcp-token": "tok"})[0], 200)
        self.assertEqual(s.handle_http(ok, {})[0], 401)
        self.assertEqual(s.handle_http(ok, {"x-mcp-token": "tokX"})[0], 401)


class SettingsTests(unittest.TestCase):
    def test_production_config_from_settings(self):
        s = Settings(); s.timeout_rerank_s = 3.0; s.request_deadline_s = 12.0
        c = production_config(s)
        self.assertFalse(c.enforce_timeouts)  # offline backend: auto => not enforced
        s.backend = "gemini"
        self.assertTrue(production_config(s).enforce_timeouts and c.resilient and c.route_entity)
        s.backend, s.enforce_timeouts = "offline", "true"
        self.assertTrue(production_config(s).enforce_timeouts)
        s.enforce_timeouts = "auto"
        self.assertEqual((c.t_rerank, c.deadline_s, c.breaker_threshold), (3.0, 12.0, 5))
        self.assertEqual(s.origins, ())


if __name__ == "__main__":
    unittest.main()
