"""Query-log sinks. Firestore in production (shared across Cloud Run instances), JSONL locally.
Privacy: question text is stored; scrub/disable (KA_SINK=none) if questions may contain secrets."""
from __future__ import annotations

import json
import time
from pathlib import Path


def _record(d: dict) -> dict:
    return {"ts": time.time(), "question": d["question"][:500], "abstained": d["abstained"], "reason": d["reason"],
            "confidence": d["confidence"], "total_ms": round(d["total_ms"], 1), "path": d["path"], "degraded": d["degraded"],
            "cited_docs": [c["doc_id"] for c in d["citations"]]}


class JsonlSink:
    def __init__(self, path: str = "data/query_log.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, d: dict) -> None:
        with self.path.open("a") as fh:
            fh.write(json.dumps(_record(d)) + "\n")


class FirestoreSink:  # pragma: no cover - needs GCP credentials
    def __init__(self, collection: str):
        from google.cloud import firestore
        self.col = firestore.Client().collection(collection)

    def __call__(self, d: dict) -> None:
        self.col.add(_record(d))


def make_sink(kind: str, collection: str = "kassist_queries"):
    return {"firestore": lambda: FirestoreSink(collection), "jsonl": JsonlSink, "none": lambda: None}[kind]()
