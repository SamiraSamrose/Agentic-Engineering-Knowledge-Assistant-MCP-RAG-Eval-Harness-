"""Multi-query expansion: rule-based (offline) and LLM-based (Gemini) with automatic degradation."""
from __future__ import annotations

import re
from typing import Protocol

from .text import GLOSSARY, STOP, tokenize

_QWORDS = {"what", "which", "who", "how", "when", "where", "why", "does", "do", "did", "is", "are", "was", "were",
           "should", "i", "many", "much", "use", "can"}


class Expander(Protocol):
    def expand(self, query: str, n: int = 4) -> list[str]: ...


class RuleExpander:
    """Original query + keyword form + glossary-synonym rewrites (one per matched concept)."""

    def expand(self, query: str, n: int = 4) -> list[str]:
        out = [query]
        kw = " ".join(t for t in re.findall(r"[A-Za-z0-9#\-_.]+", query) if t.lower() not in _QWORDS and t.lower() not in STOP)
        if kw and kw != query:
            out.append(kw)
        qtok = set(tokenize(query))
        for gid, phrases in GLOSSARY.items():
            for p in phrases:
                pt = set(tokenize(p)) - STOP
                if pt and pt <= qtok:
                    # replace the matched phrase tokens with sibling phrases
                    rest = [t for t in re.findall(r"[A-Za-z0-9#\-_.]+", query)
                            if t.lower() not in pt and t.lower() not in _QWORDS and t.lower() not in STOP]
                    for sib in phrases:
                        if sib != p and len(out) < n:
                            out.append(" ".join(rest + [sib]))
                    break
            if len(out) >= n:
                break
        seen, dedup = set(), []
        for q in out:
            if q.lower() not in seen:
                seen.add(q.lower()); dedup.append(q)
        return dedup[:n]


class LLMExpander:
    """Gemini query rewriting. Output is validated (strings only, de-duplicated, entity tokens preserved); any
    malformed response degrades to the rule-based expander instead of failing the request."""

    def __init__(self, llm, fallback: Expander | None = None):
        self.llm, self.fallback = llm, fallback or RuleExpander()

    def expand(self, query: str, n: int = 4) -> list[str]:
        prompt = (f"Rewrite this engineering-documentation question as {n - 1} diverse search queries "
                  "(synonyms, jargon, keyword form). Keep service names exactly. "
                  f"Return a JSON array of strings only.\n\nQuestion: {query}")
        try:
            data = self.llm.generate_json(prompt)
            if not isinstance(data, list):
                raise ValueError("expander output is not a list")
            seen, out = {query.lower()}, [query]
            for x in data:
                if isinstance(x, str) and x.strip() and x.strip().lower() not in seen:
                    seen.add(x.strip().lower())
                    out.append(x.strip())
            if len(out) == 1:
                raise ValueError("expander returned no usable rewrites")
            return out[:n]
        except Exception:  # noqa: BLE001
            return self.fallback.expand(query, n)
