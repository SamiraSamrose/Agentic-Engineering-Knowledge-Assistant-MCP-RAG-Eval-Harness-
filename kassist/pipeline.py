"""Baseline and agentic RAG pipelines.

Agentic flow (graph):
  analyze -> expand -> retrieve -> [rerank] -> grade -+-> answer
                                                      +-> fallback -> answer | abstain
                                                      +-> abstain
With `adaptive`, a cheap single-query first pass runs and only low-confidence queries escalate to multi-query +
rerank (confidence-gated early exit). With `route_entity`, a low-confidence query about a known service goes straight
to the deterministic entity-scoped sweep.

Every node returns a state update containing "route" (the next node), so routers are pure and the same nodes run on the
built-in engine (kassist.graph) and on LangGraph (kassist.lg_app).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from . import obslog
from .answering import Evidence, analyze_query, best_evidence
from .expand import Expander, RuleExpander
from .fusion import rrf
from .generate import ExtractiveGenerator
from .graph import END, StateGraph
from .kb import KnowledgeBase
from .llm import RunContext
from .metrics import METRICS
from .rerank import LexicalReranker, Reranker
from .resilience import CircuitBreaker, LRUCache, run_with_timeout

log = obslog.get("kassist.pipeline")


@dataclass
class PipelineConfig:
    name: str = "baseline"
    dense: bool = True
    bm25: bool = False
    multi_query: bool = False
    rerank: bool = False
    grade: bool = False          # grounding check + abstention
    fallback: bool = False
    adaptive: bool = False       # confidence-gated early exit
    route_entity: bool = False   # low first-pass confidence + KNOWN entity => skip expand/rerank, sweep that entity's chunks
    resilient: bool = False      # degrade gracefully when a stage raises / times out
    n_queries: int = 4
    k_each: int = 20
    k_cand: int = 20
    k_ctx: int = 5
    tau: float = 0.45
    tau_hi: float = 0.9
    simulate_model_latency: bool = True
    # per-stage time budgets (seconds), enforced only when `enforce_timeouts` is on (production)
    enforce_timeouts: bool = False
    t_embed: float = 2.0
    t_expand: float = 5.0
    t_rerank: float = 8.0
    t_generate: float = 10.0
    deadline_s: float = 30.0     # whole-request deadline; remaining work is cut over to `abstain`
    breaker_threshold: int = 5
    breaker_cooldown_s: float = 15.0


@dataclass
class Result:
    question: str
    answer: str = ""
    abstained: bool = False
    reason: str = ""
    confidence: float = 0.0
    citations: list = field(default_factory=list)
    path: list = field(default_factory=list)
    retrieved: list = field(default_factory=list)   # chunk ids in final context order
    latency_ms: float = 0.0       # wall-clock compute
    model_ms: float = 0.0         # modelled (offline) or measured (live) model-call time
    total_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    degraded: list = field(default_factory=list)
    error: str = ""
    cache_hit: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class Pipeline:
    STAGES = ("dense", "expand", "rerank", "generate")

    def __init__(self, kb: KnowledgeBase, cfg: PipelineConfig, expander: Optional[Expander] = None,
                 reranker: Optional[Reranker] = None, generator=None, cache: Optional[LRUCache] = None, sink=None):
        self.kb, self.cfg = kb, cfg
        self.expander = expander or RuleExpander()
        self.reranker = reranker or LexicalReranker()
        self.generator = generator or ExtractiveGenerator()
        self.embedder = kb.embedder
        self.cache, self.sink = cache, sink
        self.breakers = {n: CircuitBreaker(cfg.breaker_threshold, cfg.breaker_cooldown_s) for n in self.STAGES}
        self.graph = self._build_graph()

    # ---------------- model-call accounting ----------------
    def _model_call(self, ctx: RunContext, name: str, text_in: str, fn, out_text=lambda r: "", pre: bool = False):
        """Run `fn` and record it in the per-query ledger. Modelled runs take the latency from the model; live runs
        record measured wall time. `pre=True` records a modelled call before `fn` runs (so a failing call still costs)."""
        t0 = time.perf_counter()
        if ctx.simulate and pre:
            ctx.call(name, text_in)
        result = fn()
        if not (ctx.simulate and pre):
            ctx.call(name, text_in, out_text(result), real_ms=None if ctx.simulate else (time.perf_counter() - t0) * 1000)
        return result

    # ---------------- stages with graceful degradation ----------------
    def _guard(self, stage: str, state: dict, fn, default, timeout: float | None = None):
        cfg, br = self.cfg, self.breakers.get(stage)
        if cfg.resilient and br is not None and not br.allow():
            state["ctx"].degraded.append(f"{stage}:breaker_open")
            METRICS.inc("ka_stage_skipped_total", stage=stage)
            return default() if callable(default) else default
        try:
            out = run_with_timeout(fn, timeout, stage) if (cfg.enforce_timeouts and timeout) else fn()
            if br:
                br.record_success()
            return out
        except Exception as e:  # noqa: BLE001
            METRICS.inc("ka_stage_failures_total", stage=stage)
            obslog.event(log, "stage_failure", level=40, stage=stage, error=repr(e)[:200])
            if br:
                br.record_failure()
            if not cfg.resilient:
                raise
            state["ctx"].degraded.append(f"{stage}:{type(e).__name__}")
            return default() if callable(default) else default

    # ---------------- nodes ----------------
    def n_analyze(self, s):
        s["ctx"].stages.append("analyze")
        qi = analyze_query(s["question"], self.kb)
        upd = {"qi": qi, "escalated": False, "fallback_done": False, "route": "expand"}
        if self.cfg.grade and qi.unknown_entities:
            upd.update(route="abstain", reason="ungrounded_entity:" + ",".join(qi.unknown_entities))
        return upd

    def n_expand(self, s):
        cfg = self.cfg
        if cfg.multi_query and (not cfg.adaptive or s["escalated"]):
            def go():
                return self._model_call(s["ctx"], "expand", s["question"],
                                        lambda: self.expander.expand(s["question"], cfg.n_queries),
                                        out_text=lambda qs: " ".join(qs))
            return {"queries": self._guard("expand", s, go, lambda: [s["question"]], cfg.t_expand), "route": "retrieve"}
        return {"queries": [s["question"]], "route": "retrieve"}

    def n_retrieve(self, s):
        cfg, kb, qs = self.cfg, self.kb, s["queries"]
        rankings: list[list[int]] = []
        if cfg.dense:
            def dense():
                def run():
                    qv = self.embedder.embed(qs)
                    return [[i for i, _ in r] for r in kb.vindex.search(qv, cfg.k_each)]
                return self._model_call(s["ctx"], "embed", " ".join(qs), run, pre=True)
            d = self._guard("dense", s, dense, lambda: None, cfg.t_embed)
            if d is None and not cfg.bm25:
                # resilient emergency path: sparse-only retrieval even when the configuration is dense-only
                rankings += [[i for i, _ in kb.bm25.search(q, cfg.k_each)] for q in qs]
                s["ctx"].degraded.append("dense:fallback_to_bm25")
            elif d is not None:
                rankings += d
        if cfg.bm25:
            rankings += [[i for i, _ in kb.bm25.search(q, cfg.k_each)] for q in qs]
        fused = rrf([r for r in rankings if r])[: cfg.k_cand]
        route = "rerank" if cfg.rerank and (not cfg.adaptive or s["escalated"]) else "grade"
        return {"cands": [(kb.chunks[i], sc) for i, sc in fused], "route": route}

    def n_rerank(self, s):
        cfg = self.cfg

        def go():
            def run():
                qis = [analyze_query(q, self.kb) for q in s["queries"]]
                return self.reranker.rerank(qis, s["cands"], cfg.k_ctx)
            return self._model_call(s["ctx"], "rerank", " ".join(c.index_text[:300] for c, _ in s["cands"]), run, pre=True)

        ctx = self._guard("rerank", s, go, lambda: [c for c, _ in s["cands"]][: cfg.k_ctx], cfg.t_rerank)
        return {"context": ctx, "route": "grade"}

    def n_grade(self, s):
        cfg = self.cfg
        ctx = s.get("context") or [c for c, _ in s["cands"]][: cfg.k_ctx]
        ev = best_evidence(s["qi"], ctx)
        upd = {"context": ctx, "evidence": ev}
        if not cfg.grade:
            return {**upd, "route": "answer"}
        if cfg.adaptive and not s["escalated"]:
            if ev.grounded and ev.conf >= cfg.tau_hi:
                return {**upd, "route": "answer"}
            if cfg.route_entity and cfg.fallback and s["qi"].entities:
                return {**upd, "route": "fallback"}  # deterministic metadata route: cheaper than expand + rerank
            return {**upd, "escalated": True, "route": "expand"}
        if ev.grounded and ev.conf >= cfg.tau:
            return {**upd, "route": "answer"}
        if cfg.fallback and not s["fallback_done"]:
            return {**upd, "route": "fallback"}
        return {**upd, "route": "abstain", "reason": "low_confidence" if ev.chunk else "no_results"}

    def n_fallback(self, s):
        """Fallback route. Known entity: sweep ALL chunks of the named service(s) (metadata filter, no model call).
        No entity: keyword rewrite (model call) + BM25 over the rewritten keywords (top 50). Both bypass dense retrieval."""
        qi, kb, cfg = s["qi"], self.kb, self.cfg
        if qi.entities:
            idx = [i for e in qi.entities for i in kb.service_chunks.get(e, [])]
        else:
            fallback_q = " ".join(sorted(qi.lex))

            def go():
                return self._model_call(s["ctx"], "rewrite", s["question"],
                                        lambda: self.expander.expand(s["question"], 2)[-1], out_text=lambda q: q)
            kw = self._guard("expand", s, go, lambda: fallback_q, cfg.t_expand)
            idx = [i for i, _ in kb.bm25.search(kw or fallback_q, 50)]
        chunks = [kb.chunks[i] for i in idx]
        ev = best_evidence(qi, chunks)
        ok = ev.grounded and ev.conf >= cfg.tau
        METRICS.inc("ka_fallback_total", outcome="recovered" if ok else "failed")
        ctx = ([ev.chunk] + [c for c in chunks if c is not ev.chunk])[: cfg.k_ctx] if ev.chunk else s.get("context", [])
        upd = {"fallback_done": True, "evidence": ev, "context": ctx, "route": "answer" if ok else "abstain"}
        if not ok:
            upd["reason"] = "fallback_failed"
        return upd

    def n_answer(self, s):
        cfg, ev, qi = self.cfg, s["evidence"], s["qi"]
        ctx_chunks = [ev.chunk] + [c for c in s["context"] if ev.chunk is not c] if ev.chunk else s["context"]
        chunks = ctx_chunks[: cfg.k_ctx]
        text_in = s["question"] + " ".join(c.index_text for c in chunks)

        def go():
            return self._model_call(s["ctx"], "generate", text_in,
                                    lambda: self.generator.generate(s["question"], qi, ev, chunks), out_text=lambda r: r[0])

        # on generator failure/timeout degrade to the extractive answer from the graded evidence
        text, cited = self._guard("generate", s, go,
                                  lambda: ExtractiveGenerator().generate(s["question"], qi, ev, chunks), cfg.t_generate)
        if not text:
            return {"answer": "", "abstained": True, "reason": s.get("reason") or "generator_declined", "citations": [],
                    "route": END}
        return {"answer": text, "abstained": False, "citations": cited, "route": END}

    def n_abstain(self, s):
        return {"answer": "", "abstained": True, "citations": [], "route": END}

    EDGES = {"analyze": ["expand", "abstain"], "expand": ["retrieve"], "retrieve": ["rerank", "grade"],
             "rerank": ["grade"], "grade": ["answer", "fallback", "abstain", "expand"],
             "fallback": ["answer", "abstain"], "answer": [END], "abstain": [END]}

    def deadline_hook(self, state: dict, node: str) -> Optional[str]:
        """Cut remaining work over to `abstain` once the request deadline has passed."""
        if node in ("answer", "abstain") or "deadline" not in state:
            return None
        if time.monotonic() >= state["deadline"]:
            state["reason"] = "deadline_exceeded"
            METRICS.inc("ka_deadline_exceeded_total")
            return "abstain"
        return None

    def _build_graph(self) -> StateGraph:
        g = StateGraph()
        for name in self.EDGES:
            g.add_node(name, getattr(self, f"n_{name}"))
            g.add_conditional_edges(name, lambda st: st["route"])
        g.set_entry("analyze")
        return g

    # ---------------- public API ----------------
    def ask(self, question: str, use_cache: bool = True) -> Result:
        if self.cache is not None and use_cache:
            hit = self.cache.get(question.strip().lower())
            if hit is not None:
                METRICS.inc("ka_cache_total", result="hit")
                return Result(**{**hit.to_dict(), "cache_hit": True, "latency_ms": 0.0, "model_ms": 0.0, "total_ms": 0.0})
        rid = obslog.new_request_id()
        ctx = RunContext(seed_key=question, simulate=self.cfg.simulate_model_latency)
        t0 = time.perf_counter()
        res = Result(question=question)
        try:
            st = self.graph.run({"question": question, "ctx": ctx, "deadline": time.monotonic() + self.cfg.deadline_s},
                                pre_hook=self.deadline_hook)
            ev: Evidence | None = st.get("evidence")
            res.answer, res.abstained = st.get("answer", ""), st.get("abstained", False)
            res.reason = st.get("reason", "") if res.abstained else ""
            res.confidence = round(ev.conf, 3) if ev else 0.0
            res.citations = [{"doc_id": c.doc_id, "chunk_id": c.chunk_id, "title": c.title} for c in st.get("citations", [])]
            res.path = st["path"]
            res.retrieved = [c.chunk_id for c in st.get("context", [])]
        except Exception as e:  # noqa: BLE001
            res.error, res.abstained, res.reason = repr(e)[:200], True, "error"
        res.latency_ms = (time.perf_counter() - t0) * 1000
        res.model_ms = ctx.model_ms
        # modelled runs add modelled model time to compute time; live runs' wall-clock already contains model time
        res.total_ms = res.latency_ms + (res.model_ms if self.cfg.simulate_model_latency else 0.0)
        res.tokens_in, res.tokens_out = ctx.tokens
        res.degraded = ctx.degraded
        outcome = "error" if res.error else ("abstained" if res.abstained else "answered")
        METRICS.inc("ka_queries_total", outcome=outcome, config=self.cfg.name)
        METRICS.observe("ka_query_latency_ms", res.total_ms, config=self.cfg.name)
        obslog.event(log, "query", request_id=rid, outcome=outcome, path=res.path, reason=res.reason,
                     confidence=res.confidence, total_ms=round(res.total_ms, 1), degraded=res.degraded)
        if self.cache is not None and use_cache and not res.error:
            self.cache.put(question.strip().lower(), res)
            METRICS.inc("ka_cache_total", result="miss")
        if self.sink:
            try:
                self.sink(res.to_dict())
            except Exception as e:  # noqa: BLE001 - the log sink must never break serving
                obslog.event(log, "sink_failure", level=40, error=repr(e)[:200])
        return res


# ---------------- named configurations used by the ablation ----------------
def ablation_configs(tau: float = 0.45, tau_hi: float = 0.9) -> list[tuple[PipelineConfig, str]]:
    """(config, chunker) pairs, each row adding exactly one capability to the previous."""
    P = PipelineConfig
    return [
        (P(name="R0 baseline (naive RAG)"), "fixed"),
        (P(name="R1 +structure chunks w/ context prefix"), "structure"),
        (P(name="R2 +hybrid BM25 (RRF)", bm25=True), "structure"),
        (P(name="R3 +multi-query", bm25=True, multi_query=True), "structure"),
        (P(name="R4 +rerank", bm25=True, multi_query=True, rerank=True), "structure"),
        (P(name="R5 +grounding/abstain", bm25=True, multi_query=True, rerank=True, grade=True, tau=tau), "structure"),
        (P(name="R6 +fallback route", bm25=True, multi_query=True, rerank=True, grade=True, fallback=True, tau=tau), "structure"),
        (P(name="R7 +adaptive early-exit (full)", bm25=True, multi_query=True, rerank=True, grade=True, fallback=True,
           adaptive=True, resilient=True, tau=tau, tau_hi=tau_hi), "structure"),
        (P(name="R8 +entity-routed fallback (needs metadata)", bm25=True, multi_query=True, rerank=True, grade=True,
           fallback=True, adaptive=True, route_entity=True, resilient=True, tau=tau, tau_hi=tau_hi), "structure"),
    ]


def search_chunks(pipe: "Pipeline", query: str, k: int = 5, service: str | None = None) -> list[dict]:
    """Retrieval-only entry point (no generation): multi-query hybrid retrieval + rerank, optional service filter."""
    from .answering import analyze_query as _aq
    ctx = RunContext(seed_key=query, simulate=False)
    st = {"question": query, "ctx": ctx, "escalated": True}
    st.update(pipe.n_expand(st))
    st.update(pipe.n_retrieve(st))
    cands = st["cands"]
    if service:
        cands = [(c, sc) for c, sc in cands if c.service == service] or \
                [(pipe.kb.chunks[i], 0.0) for i in pipe.kb.service_chunks.get(service, [])]
    qis = [_aq(q, pipe.kb) for q in st["queries"]]
    ranked = pipe._guard("rerank", st, lambda: pipe.reranker.rerank(qis, cands, k),
                         lambda: [c for c, _ in cands][:k], pipe.cfg.t_rerank)
    return [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title, "heading": c.heading, "text": c.text}
            for c in ranked[:k]]
