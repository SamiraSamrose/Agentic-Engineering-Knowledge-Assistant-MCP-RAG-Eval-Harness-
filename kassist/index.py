"""Vector index (FAISS if installed, numpy otherwise) and a sparse BM25 index."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .text import content_tokens


class VectorIndex:
    def __init__(self, matrix: np.ndarray):
        self.matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self._faiss = None
        try:  # optional
            import faiss  # type: ignore
            idx = faiss.IndexFlatIP(self.matrix.shape[1])
            idx.add(self.matrix)
            self._faiss = idx
        except Exception:  # noqa: BLE001
            pass

    @property
    def engine(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    def search(self, queries: np.ndarray, k: int) -> list[list[tuple[int, float]]]:
        k = min(k, self.matrix.shape[0])
        if self._faiss is not None:
            scores, ids = self._faiss.search(np.ascontiguousarray(queries, dtype=np.float32), k)
            return [[(int(i), float(s)) for i, s in zip(ir, sr) if i >= 0] for ir, sr in zip(ids, scores)]
        sims = queries @ self.matrix.T
        out = []
        for row in sims:
            top = np.argpartition(-row, k - 1)[:k]
            top = top[np.argsort(-row[top])]
            out.append([(int(i), float(row[i])) for i in top])
        return out


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lens = []
        for r, t in enumerate(texts):
            toks = content_tokens(t)
            lens.append(len(toks))
            tf: dict[int, int] = {}
            for tok in toks:
                j = vocab.setdefault(tok, len(vocab))
                tf[j] = tf.get(j, 0) + 1
            for j, c in tf.items():
                rows.append(r); cols.append(j); vals.append(c)
        n, V = len(texts), len(vocab)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(n, V), dtype=np.float32)
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        avg = max(float(np.mean(lens)), 1.0)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * np.asarray(lens, dtype=np.float32)[tf.row] / avg)
        w = tf.data * (k1 + 1) / denom * idf[tf.col]
        self.W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=(n, V), dtype=np.float32)
        self.vocab, self.n = vocab, n

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q = np.zeros(len(self.vocab), dtype=np.float32)
        hit = False
        for t in set(content_tokens(query)):
            j = self.vocab.get(t)
            if j is not None:
                q[j] = 1.0
                hit = True
        if not hit:
            return []
        scores = self.W @ q
        k = min(k, self.n)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]
