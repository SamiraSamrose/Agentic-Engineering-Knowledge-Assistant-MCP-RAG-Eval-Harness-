"""Benchmark runner: metrics, ablation, threshold tuning on dev, results rendering."""
from __future__ import annotations

import statistics
from collections import defaultdict

import numpy as np

from ..config import Settings
from ..pipeline import Pipeline
from .judge import RuleJudge, value_in

_S = Settings()
PRICE_IN, PRICE_OUT = _S.price_in_per_m, _S.price_out_per_m  # $/1M tokens (KA_PRICE_IN_PER_M / KA_PRICE_OUT_PER_M)


def run_queries(pipe: Pipeline, qa: list[dict], kb, judge=None) -> list[dict]:
    judge = judge or RuleJudge()
    by_id = {c.chunk_id: c for c in kb.chunks}
    rows = []
    for q in qa:
        res = pipe.ask(q["question"], use_cache=False)
        j = judge.judge(q, res)
        hit5 = None
        if q["answerable"]:
            hit5 = any(by_id[cid].doc_id == q["gold_doc_id"] and value_in(by_id[cid].text, q["gold_value"])
                       for cid in res.retrieved[:5])
        rows.append(dict(qid=q["qid"], category=q["category"], answerable=q["answerable"], verdict=j["verdict"],
                         success=j["success"], hit5=hit5, latency_ms=res.latency_ms, model_ms=res.model_ms,
                         total_ms=res.total_ms, tokens_in=res.tokens_in, tokens_out=res.tokens_out,
                         path=" ".join(res.path), degraded=bool(res.degraded)))
    return rows


def _pct(x, p):
    return float(np.percentile(x, p)) if len(x) else 0.0


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    tot = [r["total_ms"] for r in rows]
    cost = sum(r["tokens_in"] * PRICE_IN + r["tokens_out"] * PRICE_OUT for r in rows) / 1e6
    cats = defaultdict(list)
    for r in rows:
        cats[r["category"]].append(r["success"])
    return {
        "n": n,
        "success": sum(r["success"] for r in rows) / n,
        "failure_rate": 1 - sum(r["success"] for r in rows) / n,
        "acc_answerable": (sum(r["success"] for r in ans) / len(ans)) if ans else 0.0,
        "abstain_acc_unanswerable": (sum(r["success"] for r in una) / len(una)) if una else 0.0,
        "wrong_answer_rate": sum(r["verdict"] == "wrong_answer" for r in rows) / n,
        "false_abstain_rate": (sum(r["verdict"] == "false_abstain" for r in ans) / len(ans)) if ans else 0.0,
        "hallucination_rate": (sum(r["verdict"] == "hallucination" for r in una) / len(una)) if una else 0.0,
        "error_rate": sum(r["verdict"] == "error" for r in rows) / n,
        "hit@5": float(np.mean([r["hit5"] for r in ans])) if ans else 0.0,
        "p50_ms": _pct(tot, 50), "p95_ms": _pct(tot, 95), "mean_ms": float(np.mean(tot)),
        "compute_p95_ms": _pct([r["latency_ms"] for r in rows], 95),
        "tokens_per_q": float(np.mean([r["tokens_in"] + r["tokens_out"] for r in rows])),
        "cost_per_1k_usd": cost / n * 1000,
        "by_category": {c: float(np.mean(v)) for c, v in sorted(cats.items())},
        "escalation_rate": sum(r["path"].count("expand") > 1 for r in rows) / n,
        "fallback_rate": sum("fallback" in r["path"].split() for r in rows) / n,
        "degraded_rate": sum(r["degraded"] for r in rows) / n,
    }


def tune_tau(make_pipe, qa_dev: list[dict], kb, grid=None) -> tuple[float, dict]:
    grid = grid or [round(x, 2) for x in np.arange(0.10, 0.86, 0.05)]
    scores = {}
    for tau in grid:
        scores[tau] = summarize(run_queries(make_pipe(tau), qa_dev, kb))["success"]
    best = max(scores.values())
    tied = [t for t, s in scores.items() if s >= best - 1e-9]
    return float(statistics.median(tied)), scores


def tune_tau_hi(make_pipe, qa_dev, kb, reference_success: float, tol: float = 0.005, grid=None) -> tuple[float, dict]:
    """Smallest early-exit threshold (=most latency saved) that keeps dev success within `tol` of the non-adaptive pipeline."""
    grid = grid or [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
    scores = {}
    for th in grid:
        scores[th] = summarize(run_queries(make_pipe(th), qa_dev, kb))["success"]
    for th in grid:
        if scores[th] >= reference_success - tol:
            return th, scores
    return grid[-1], scores


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(values, dtype=float)
    means = rng.choice(a, size=(n, len(a)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff_ci(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean(b-a) with 95% paired-bootstrap CI (same queries in both arms)."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
