"""Rerankers over fused candidates."""
from __future__ import annotations

from typing import Protocol

from .answering import QueryInfo, chunk_rerank_score
from .chunking import Chunk


class Reranker(Protocol):
    def rerank(self, qis: list[QueryInfo], cands: list[tuple[Chunk, float]], k: int) -> list[Chunk]: ...


class LexicalReranker:
    """Offline stand-in for a cross-encoder / LLM listwise reranker: scores (query, chunk) jointly by best-sentence
    evidence plus entity presence, with the first-stage RRF score as a tiebreaker."""

    def rerank(self, qis, cands, k):
        mx = max((s for _, s in cands), default=1.0) or 1.0
        scored = [(chunk_rerank_score(qis, c) + 0.1 * (s / mx), c) for c, s in cands]
        scored.sort(key=lambda t: -t[0])
        return [c for _, c in scored[:k]]


class LLMReranker:  # pragma: no cover - needs credentials
    def __init__(self, llm, fallback: Reranker | None = None, max_words: int = 60):
        self.llm, self.fallback, self.max_words = llm, fallback or LexicalReranker(), max_words

    def rerank(self, qis, cands, k):
        q = qis[0].text
        items = "\n".join(f"[{i}] " + " ".join(c.index_text.split()[: self.max_words]) for i, (c, _) in enumerate(cands))
        prompt = (f"Question: {q}\n\nPassages:\n{items}\n\nReturn a JSON array of the passage numbers that best answer the "
                  f"question, most relevant first, at most {k} numbers.")
        order = [int(i) for i in self.llm.generate_json(prompt) if isinstance(i, int) and 0 <= i < len(cands)]
        seen, out = set(), []
        for i in order:
            if i not in seen:
                seen.add(i); out.append(cands[i][0])
        return out[:k] or self.fallback.rerank(qis, cands, k)
