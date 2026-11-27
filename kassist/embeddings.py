"""Embedders. HashingEmbedder is an offline stand-in for a hosted model (Vertex text-embedding-005)."""
from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    dim: int
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing of unigrams+bigrams, sublinear TF, L2-normalised. Deliberately *no IDF*:
    this is the naive dense baseline whose weakness (boilerplate dominates similarity) the pipeline fixes."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            toks = tokenize(t)
            feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            counts: dict[int, float] = {}
            for f in feats:
                h = zlib.crc32(f.encode())
                idx = h % self.dim
                sign = 1.0 if (h >> 20) & 1 else -1.0
                counts[idx] = counts.get(idx, 0.0) + sign
            for idx, c in counts.items():
                if c != 0.0:  # signed collisions can cancel exactly
                    out[r, idx] = np.sign(c) * (1.0 + np.log(abs(c)))
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return out / n


class VertexEmbedder:
    """Vertex AI text embeddings (google-genai SDK). Batches of `batch`, L2-normalised, bounded retries on 429/503."""

    def __init__(self, project: str, location: str, model: str, dim: int = 768, batch: int = 100,
                 timeout_s: float = 2.0, max_retries: int = 1, base_delay_s: float = 0.2, budget=None):
        from google import genai
        from google.genai import types
        from .resilience import RetryBudget
        self.client = genai.Client(vertexai=True, project=project, location=location,
                                   http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.model, self.dim, self.batch = model, dim, batch
        self.max_retries, self.base_delay_s, self.budget = max_retries, base_delay_s, budget or RetryBudget()

    def embed(self, texts: list[str]) -> np.ndarray:
        from google.genai import types
        from .resilience import retry_call
        cfg = types.EmbedContentConfig(output_dimensionality=self.dim)
        vecs: list = []
        for i in range(0, len(texts), self.batch):
            part = texts[i:i + self.batch]
            res = retry_call(lambda: self.client.models.embed_content(model=self.model, contents=part, config=cfg),
                             budget=self.budget, max_retries=self.max_retries, base_delay_s=self.base_delay_s,
                             stage="embed")
            vecs.extend(e.values for e in res.embeddings)
        a = np.asarray(vecs, dtype=np.float32)
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
