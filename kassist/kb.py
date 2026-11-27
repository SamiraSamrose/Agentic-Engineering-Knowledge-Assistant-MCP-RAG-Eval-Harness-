"""KnowledgeBase: docs + chunks + dense index + BM25 + entity lexicon, built once and shared."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .chunking import Chunk
from .corpus import Doc
from .embeddings import Embedder
from .index import BM25Index, VectorIndex


@dataclass
class EntityLexicon:
    services: set[str]
    name_parts: set[str]

    @classmethod
    def from_docs(cls, docs: list[Doc]) -> "EntityLexicon":
        s = {d.service for d in docs}
        return cls(s, {p for x in s for p in x.split("-")})

    def looks_like_service(self, tok: str) -> bool:
        """Fail closed: a two-part compound that shares ANY part with a known service name is treated as an (unknown)
        service reference. Requiring both parts failed open for names like 'audit-monitor' when only 'monitor' is known."""
        parts = tok.split("-")
        return len(parts) == 2 and any(p in self.name_parts for p in parts)


class KnowledgeBase:
    def __init__(self, docs: list[Doc], chunker, embedder: Embedder, cache_dir: Optional[str] = None):
        self.docs = {d.doc_id: d for d in docs}
        self.chunker, self.embedder = chunker, embedder
        self.chunks: list[Chunk] = [c for d in docs for c in chunker.chunk(d)]
        self.lexicon = EntityLexicon.from_docs(docs)
        self.service_chunks: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            self.service_chunks.setdefault(c.service, []).append(i)
        texts = [c.index_text for c in self.chunks]
        self.vectors = self._embed_cached(texts, cache_dir)
        self.vindex = VectorIndex(self.vectors)
        self.bm25 = BM25Index(texts)

    def _embed_cached(self, texts: list[str], cache_dir: Optional[str]) -> np.ndarray:
        if not cache_dir:
            return self.embedder.embed(texts)
        key = hashlib.sha256(("\n".join(texts[:50]) + str(len(texts)) + type(self.embedder).__name__ +
                              str(self.embedder.dim) + self.chunker.name).encode()).hexdigest()[:16]
        p = Path(cache_dir) / f"emb-{key}.npy"
        if p.exists():
            return np.load(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        v = self.embedder.embed(texts)
        np.save(p, v)
        return v

    def stats(self) -> dict:
        return {"docs": len(self.docs), "chunks": len(self.chunks), "services": len(self.lexicon.services),
                "vector_engine": self.vindex.engine, "dim": int(self.vectors.shape[1]), "chunker": self.chunker.name}
