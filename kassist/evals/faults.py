"""Fault injection: wrap pipeline dependencies so they fail with probability p."""
from __future__ import annotations

import random


class InjectedFault(RuntimeError):
    pass


class _Flaky:
    def __init__(self, inner, p: float, seed: int):
        self.inner, self.p, self.rng = inner, p, random.Random(seed)
        self.calls = self.faults = 0

    def _maybe(self):
        self.calls += 1
        if self.rng.random() < self.p:
            self.faults += 1
            raise InjectedFault("injected dependency failure (timeout/5xx)")

    def __getattr__(self, name):
        return getattr(self.inner, name)


class FlakyEmbedder(_Flaky):
    def embed(self, texts):
        self._maybe()
        return self.inner.embed(texts)


class FlakyExpander(_Flaky):
    def expand(self, query, n=4):
        self._maybe()
        return self.inner.expand(query, n)


class FlakyReranker(_Flaky):
    def rerank(self, qis, cands, k):
        self._maybe()
        return self.inner.rerank(qis, cands, k)
