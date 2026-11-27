"""Assistant facade: builds KB + pipeline for the selected backend; used by the MCP server and the REST/HTTP layer."""
from __future__ import annotations

from pathlib import Path

from . import obslog
from .chunking import LLMChunker, StructureChunker
from .config import Settings
from .corpus import generate_corpus, load_docs, save_docs
from .factory import components
from .kb import KnowledgeBase
from .pipeline import Pipeline, PipelineConfig, search_chunks
from .resilience import LRUCache

log = obslog.get("kassist.app")


class Assistant:
    def __init__(self, kb: KnowledgeBase, pipeline: Pipeline):
        self.kb, self.pipeline = kb, pipeline

    def ask(self, question: str) -> dict:
        d = self.pipeline.ask(question).to_dict()
        return {k: d[k] for k in ("answer", "abstained", "reason", "confidence", "citations", "path", "total_ms",
                                  "degraded", "cache_hit")}

    def search(self, query: str, k: int = 5, service: str | None = None) -> list[dict]:
        return search_chunks(self.pipeline, query, k, service)

    def get_document(self, doc_id: str) -> dict | None:
        d = self.kb.docs.get(doc_id)
        return None if d is None else {"doc_id": d.doc_id, "title": d.title, "service": d.service, "team": d.team,
                                       "kind": d.kind, "text": d.text}

    def stats(self) -> dict:
        return self.kb.stats()


def production_config(s: Settings) -> PipelineConfig:
    """Production configuration (R8): adaptive early exit + entity-routed fallback + stage guards, with the time
    budgets, request deadline and breaker settings from `Settings`. Set route_entity=False for corpora without
    service metadata (R7)."""
    return PipelineConfig(
        name="prod", bm25=True, multi_query=True, rerank=True, grade=True, fallback=True, adaptive=True,
        route_entity=True, resilient=True, tau=s.tau_answer, tau_hi=s.tau_early_exit,
        simulate_model_latency=(s.backend != "gemini"), enforce_timeouts=s.timeouts_enforced,
        t_embed=s.timeout_embed_s, t_expand=s.timeout_expand_s, t_rerank=s.timeout_rerank_s,
        t_generate=s.timeout_generate_s, deadline_s=s.request_deadline_s,
        breaker_threshold=s.breaker_threshold, breaker_cooldown_s=s.breaker_cooldown_s)


def build_assistant(s: Settings | None = None, n_services: int = 600, sink=None) -> Assistant:
    s = s or Settings()
    p = Path(s.corpus_path)
    if p.exists():
        docs = load_docs(p)
    else:
        docs, _ = generate_corpus(n_services)
        save_docs(docs, p)
        obslog.event(log, "corpus_generated", docs=len(docs), path=str(p))
    embedder, kwargs, llm = components(s)
    chunker = LLMChunker(llm) if (s.chunker == "llm" and llm is not None) else StructureChunker()
    kb = KnowledgeBase(docs, chunker, embedder, s.cache_dir)
    pipe = Pipeline(kb, production_config(s), cache=LRUCache(s.response_cache_size), sink=sink, **kwargs)
    obslog.event(log, "assistant_ready", **kb.stats(), backend=s.backend)
    return Assistant(kb, pipe)
