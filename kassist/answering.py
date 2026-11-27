"""Query analysis, sentence-level evidence scoring, grading. Shared by every pipeline configuration
so ablations isolate the *retrieval/routing* changes rather than answer extraction."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .kb import KnowledgeBase
from .chunking import Chunk
from .text import concepts_of, content_tokens, split_sentences

_COMPOUND = re.compile(r"[a-z0-9]+-[a-z0-9]+")


@dataclass
class QueryInfo:
    text: str
    entities: list[str] = field(default_factory=list)          # known services mentioned
    unknown_entities: list[str] = field(default_factory=list)  # service-shaped names absent from the corpus
    concepts: frozenset = frozenset()
    lex: frozenset = frozenset()


def analyze_query(q: str, kb: KnowledgeBase) -> QueryInfo:
    low = q.lower()
    cands = _COMPOUND.findall(low)
    known = [c for c in cands if c in kb.lexicon.services]
    unknown = [c for c in cands if c not in kb.lexicon.services and kb.lexicon.looks_like_service(c)]
    ent_toks = set()
    for c in known + unknown:
        ent_toks.add(c)
        ent_toks.update(c.split("-"))
    lex = frozenset(t for t in content_tokens(q) if t not in ent_toks)
    return QueryInfo(q, known, unknown, concepts_of(q), lex)


@dataclass
class Evidence:
    chunk: Chunk | None
    sentence: str
    conf: float          # 0..1 support for the question (concept coverage + lexical overlap)
    has_entity: bool
    rank_score: float

    @property
    def grounded(self) -> bool:
        return self.chunk is not None and self.has_entity


def sentence_conf(qi: QueryInfo, sent: str) -> float:
    cov = len(qi.concepts & concepts_of(sent)) / len(qi.concepts) if qi.concepts else 0.0
    lex = len(qi.lex & set(content_tokens(sent))) / len(qi.lex) if qi.lex else 0.0
    return 0.7 * cov + 0.3 * lex


def chunk_has_entity(qi: QueryInfo, c: Chunk) -> bool:
    if not qi.entities:
        return True
    return any(e in c.index_text.lower() for e in qi.entities)


def best_evidence(qi: QueryInfo, chunks: list[Chunk]) -> Evidence:
    best = Evidence(None, "", 0.0, False, -1.0)
    for c in chunks:
        has = chunk_has_entity(qi, c)
        for s in split_sentences(c.text):
            conf = sentence_conf(qi, s)
            rs = conf + (1.0 if has else 0.0)
            if rs > best.rank_score + 1e-9:  # strict: earlier (higher ranked) chunk wins ties
                best = Evidence(c, s, conf, has, rs)
    return best


def chunk_rerank_score(qis: list[QueryInfo], c: Chunk) -> float:
    """Joint (query, chunk) relevance used by the offline reranker: best sentence over all query variants."""
    top = 0.0
    for qi in qis:
        has = chunk_has_entity(qi, c)
        m = max((sentence_conf(qi, s) for s in split_sentences(c.text)), default=0.0)
        top = max(top, m + (1.0 if has else 0.0))
    return top
