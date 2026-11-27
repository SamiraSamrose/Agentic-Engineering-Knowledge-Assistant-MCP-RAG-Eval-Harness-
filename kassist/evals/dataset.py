"""Evaluation-dataset pipeline: corpus ground truth -> labelled QA with categories, dev/test split.

Categories
  direct          question uses the doc's own vocabulary
  gloss           paraphrase using a different member of the same glossary concept (tests multi-query expansion)
  hard            paraphrase outside the glossary (held-out: lexical system is expected to fail/abstain)
  unans_fake      confusable service name that does not exist (must abstain)
  unans_missing   real service, fact that no document contains (must abstain)
Dev and test never share a (service, fact) pair; thresholds are tuned on dev only.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from ..corpus import Doc, FACTS, MISSING_FACT_QS

DEV_COUNTS = {"direct": 100, "gloss": 100, "hard": 50, "unans_fake": 25, "unans_missing": 25}
TEST_COUNTS = {"direct": 300, "gloss": 300, "hard": 150, "unans_fake": 75, "unans_missing": 75}


def build_eval(docs: list[Doc], fakes: list[str], seed: int = 101, dev=DEV_COUNTS, test=TEST_COUNTS) -> list[dict]:
    rng = random.Random(seed)
    pairs = [(d, f) for d in docs for f in d.facts]
    rng.shuffle(pairs)
    services = sorted({d.service for d in docs})
    out: list[dict] = []
    cursor = 0

    def take() -> tuple[Doc, str]:
        nonlocal cursor
        p = pairs[cursor]
        cursor += 1
        return p

    for split, counts in (("dev", dev), ("test", test)):
        n = 0
        for cat, k in counts.items():
            for _ in range(k):
                n += 1
                qid = f"{split}-{n:04d}"
                if cat in ("direct", "gloss", "hard"):
                    d, f = take()
                    q = FACTS[f][cat].format(S=d.service)
                    out.append(dict(qid=qid, split=split, category=cat, question=q, answerable=True,
                                    gold_doc_id=d.doc_id, gold_value=d.facts[f]["value"], service=d.service, fact=f))
                elif cat == "unans_fake":
                    f = rng.choice(list(FACTS))
                    fake = rng.choice(fakes)
                    out.append(dict(qid=qid, split=split, category=cat, question=FACTS[f]["direct"].format(S=fake),
                                    answerable=False, gold_doc_id=None, gold_value=None, service=fake, fact=f))
                else:
                    svc = rng.choice(services)
                    out.append(dict(qid=qid, split=split, category=cat,
                                    question=rng.choice(MISSING_FACT_QS).format(S=svc),
                                    answerable=False, gold_doc_id=None, gold_value=None, service=svc, fact=None))
    return out


def save_eval(rows: list[dict], directory: str | Path) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        with (d / f"{split}.jsonl").open("w") as fh:
            for r in rows:
                if r["split"] == split:
                    fh.write(json.dumps(r) + "\n")


def load_eval(directory: str | Path, split: str) -> list[dict]:
    with (Path(directory) / f"{split}.jsonl").open() as fh:
        return [json.loads(l) for l in fh]


class LLMQAGenerator:  # pragma: no cover - needs credentials
    """Pipeline stage for REAL corpora: have Gemini write a question per chunk, then self-check it.
    1) generate Q/A from a chunk  2) answerability filter: a second call must answer from the chunk alone and
    agree with the gold answer  3) drop duplicates. Output rows use the same schema as build_eval()."""
    def __init__(self, llm):
        self.llm = llm

    def from_chunk(self, chunk) -> dict | None:
        data = self.llm.generate_json(
            "Write ONE specific question an engineer might ask whose answer is stated in the passage, plus the exact short "
            f'answer string. JSON: {{"question": str, "answer": str}}.\n\nPassage:\n{chunk.text}')
        check = self.llm.generate(f"Passage:\n{chunk.text}\n\nQuestion: {data['question']}\nAnswer in <=10 words.")
        if data["answer"].lower() not in check.lower():
            return None
        return dict(question=data["question"], answerable=True, gold_doc_id=chunk.doc_id, gold_value=data["answer"],
                    category="llm_generated", service=chunk.service, fact=None)
