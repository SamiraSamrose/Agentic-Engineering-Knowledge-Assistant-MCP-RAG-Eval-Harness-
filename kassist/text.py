"""Tokenisation and the engineering glossary (synonym groups -> concept ids)."""
from __future__ import annotations

import re
from functools import lru_cache

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[-_.]")
STOP = frozenset(
    "a an the of to for in on is are was were what which who whom how when where why does do did be by with and or "
    "at as it its this that from can i should would will me my we our us there their into than then so if".split()
)
# NB: "its" is a stopword, so phrases like "store its state" reduce to {store, state}.

# Concept id -> interchangeable phrases. A concept matches when ALL tokens of ANY phrase occur in the text.
GLOSSARY: dict[str, list[str]] = {
    "port": ["port", "tcp port", "listening socket", "bind address"],
    "connlimit": ["connection limit", "connection cap", "connection ceiling", "max connections"],
    "timeout": ["timeout", "time out", "deadline"],
    "retries": ["retries", "retry", "retry limit", "retry budget"],
    "slo": ["latency slo", "latency target", "p99 target"],
    "oncall": ["oncall", "on call", "pager rotation", "pager"],
    "channel": ["slack channel", "chat channel", "escalation channel"],
    "rollback": ["roll back", "rollback", "revert"],
    "datastore": ["store its state", "datastore", "database", "persistence layer"],
    "rejected": ["rejected alternative", "discarded option", "ruled out option"],
    "decision": ["adopted", "ratified", "approved", "accepted"],
    "incident": ["incident id", "incident number", "incident ticket", "tracked"],
    "rootcause": ["root cause", "underlying cause"],
    "duration": ["duration", "outage length"],
    "owner": ["owned", "owns", "owner", "ownership", "maintainer", "maintains", "responsible team"],
    "language": ["written", "language", "implemented"],
}


def stem(tok: str) -> str:
    if tok.isalpha() and len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


@lru_cache(maxsize=200_000)
def _tokenize_cached(text: str) -> tuple[str, ...]:
    out: list[str] = []
    for m in _TOKEN_RE.findall(text.lower()):
        if _SPLIT_RE.search(m):
            out.append(m)
            out.extend(stem(p) for p in _SPLIT_RE.split(m) if p)
        else:
            out.append(stem(m))
    return tuple(out)


def tokenize(text: str) -> list[str]:
    return list(_tokenize_cached(text))


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOP]


_GROUP_TOKSETS: list[tuple[str, list[frozenset[str]]]] = [
    (gid, [frozenset(tokenize(p)) - STOP for p in phrases]) for gid, phrases in GLOSSARY.items()
]


@lru_cache(maxsize=200_000)
def concepts_of(text: str) -> frozenset[str]:
    toks = set(_tokenize_cached(text))
    return frozenset(gid for gid, sets in _GROUP_TOKSETS if any(s and s <= toks for s in sets))


@lru_cache(maxsize=4096)
def split_sentences(text: str) -> tuple[str, ...]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return tuple(p.strip() for p in parts if p and p.strip())


def estimate_tokens(text: str) -> int:
    return int(len(text.split()) * 1.35) + 1
