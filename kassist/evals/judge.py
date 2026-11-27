"""Judges. RuleJudge is deterministic ground-truth scoring; LLMJudge is the Gemini rubric judge
(MT-Bench/LLM-as-a-judge style, Zheng et al. 2023). `cohen_kappa` quantifies their agreement."""
from __future__ import annotations

import re
from collections import Counter


def value_in(text: str, value: str) -> bool:
    return bool(re.search(r"(?<![\w-])" + re.escape(value.lower()) + r"(?![\w-])", text.lower()))


class RuleJudge:
    def judge(self, qa: dict, res) -> dict:
        if res.error:
            return {"verdict": "error", "success": False}
        if qa["answerable"]:
            if res.abstained:
                return {"verdict": "false_abstain", "success": False}
            ok = value_in(res.answer, qa["gold_value"]) and bool(res.citations) and res.citations[0]["doc_id"] == qa["gold_doc_id"]
            return {"verdict": "correct" if ok else "wrong_answer", "success": ok}
        return {"verdict": "abstain_ok" if res.abstained else "hallucination", "success": res.abstained}


class LLMJudge:  # pragma: no cover - needs credentials
    PROMPT = ("You are grading a documentation assistant. Gold answer: {gold}\n(NOT_ANSWERABLE means the correct behaviour is "
              "to decline.)\nQuestion: {q}\nAssistant answer: {a}\nCited passage: {ctx}\n\nReturn JSON "
              '{{"correct": true|false, "faithful": true|false, "reason": str}}. "faithful" = every claim is supported by '
              "the cited passage.")

    def __init__(self, llm):
        self.llm = llm

    def judge(self, qa: dict, res, cited_text: str = "") -> dict:
        gold = qa["gold_value"] if qa["answerable"] else "NOT_ANSWERABLE"
        out = self.llm.generate_json(self.PROMPT.format(gold=gold, q=qa["question"], a=res.answer or "(declined)", ctx=cited_text))
        ok = bool(out.get("correct")) and bool(out.get("faithful", True))
        return {"verdict": "correct" if ok else "wrong", "success": ok, "reason": out.get("reason", "")}


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    assert len(a) == len(b) and a
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in (True, False))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
