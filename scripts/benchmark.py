#!/usr/bin/env python
"""Reproducible benchmark: ablation R0..R7 on the held-out test split, thresholds tuned on dev only."""
import argparse, json, platform, sys, time
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import logging
import numpy as np
logging.getLogger('kassist').setLevel(logging.CRITICAL)  # keep benchmark output readable
from kassist.chunking import FixedWindowChunker, StructureChunker
from kassist.corpus import load_docs
from kassist.config import Settings
from kassist.factory import components
from kassist.evals.bench import (bootstrap_ci, paired_diff_ci, run_queries, summarize, tune_tau, tune_tau_hi)
from kassist.evals.dataset import load_eval
from kassist.kb import KnowledgeBase
from kassist.pipeline import Pipeline, ablation_configs

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", default="data/corpus/docs.jsonl")
ap.add_argument("--eval-dir", default="data/eval")
ap.add_argument("--out", default="results")
ap.add_argument("--cache", default="data/cache")
a = ap.parse_args()

t0 = time.time()
docs = load_docs(a.corpus)
dev, test = load_eval(a.eval_dir, "dev"), load_eval(a.eval_dir, "test")
meta = json.loads(Path(a.eval_dir, "META.json").read_text())
settings = Settings()
emb, extra, _llm = components(settings)   # offline by default; KA_BACKEND=gemini => real Vertex calls, real latency
SIM = settings.backend != 'gemini'
kbs = {"fixed": KnowledgeBase(docs, FixedWindowChunker(80), emb, a.cache),
       "structure": KnowledgeBase(docs, StructureChunker(), emb, a.cache)}
print("KB:", {k: v.stats()["chunks"] for k, v in kbs.items()}, f"build {time.time()-t0:.1f}s", flush=True)

cfgs = ablation_configs()
full_cfg = dict((c.name, c) for c, _ in cfgs)
r6 = [c for c, _ in cfgs if c.name.startswith("R6")][0]
r7 = [c for c, _ in cfgs if c.name.startswith("R7")][0]
kb_s = kbs["structure"]

tau, tau_curve = tune_tau(lambda t: Pipeline(kb_s, replace(r6, tau=t, simulate_model_latency=SIM), **extra), dev, kb_s)
dev_r6 = summarize(run_queries(Pipeline(kb_s, replace(r6, tau=tau, simulate_model_latency=SIM), **extra), dev, kb_s))["success"]
tau_hi, hi_curve = tune_tau_hi(lambda th: Pipeline(kb_s, replace(r7, tau=tau, tau_hi=th, simulate_model_latency=SIM), **extra), dev, kb_s, dev_r6)
print(f"tuned on dev: tau={tau} tau_hi={tau_hi}", flush=True)

results, per_query = [], {}
for cfg, chunker in cfgs:
    cfg = replace(cfg, tau=tau, tau_hi=tau_hi, simulate_model_latency=SIM)
    kb = kbs[chunker]
    rows = run_queries(Pipeline(kb, cfg, **extra), test, kb)
    s = summarize(rows)
    s["config"] = cfg.name
    lo, hi = bootstrap_ci([float(r["success"]) for r in rows])
    s["success_ci95"] = [lo, hi]
    per_query[cfg.name] = [float(r["success"]) for r in rows]
    results.append(s)
    print(f"{cfg.name:42s} success={s['success']:.3f} fail={s['failure_rate']:.3f} hit@5={s['hit@5']:.3f} "
          f"p95={s['p95_ms']:.0f}ms halluc={s['hallucination_rate']:.3f}", flush=True)

# early-exit Pareto (reported, NOT used for selection): sweep tau_hi on the test split
pareto = []
for th in [0.6, 0.7, 0.8, 0.9, 1.1]:
    for label, extra_cfg in (("R7", {}), ("R8", {"route_entity": True})):
        c = replace(r7, tau=tau, tau_hi=th, simulate_model_latency=SIM, **extra_cfg)
        sm = summarize(run_queries(Pipeline(kb_s, c, **extra), test, kb_s))
        pareto.append({"variant": label, "tau_hi": th, "success": sm["success"], "p50_ms": sm["p50_ms"],
                       "mean_ms": sm["mean_ms"], "p95_ms": sm["p95_ms"], "escalation_rate": sm["escalation_rate"]})

base, final = results[0], [x for x in results if x["config"].startswith("R7")][0]
r8 = results[-1]
d, dlo, dhi = paired_diff_ci(per_query[base["config"]], per_query[final["config"]])
always_on = [x for x in results if x["config"].startswith("R6")][0]
headline = {
    "n_docs": meta["docs"], "n_chunks": len(kb_s.chunks), "n_test_queries": len(test), "tau": tau, "tau_hi": tau_hi,
    "failure_rate_baseline": base["failure_rate"], "failure_rate_final": final["failure_rate"],
    "failure_reduction_rel": 1 - final["failure_rate"] / base["failure_rate"],
    "success_gain_abs": d, "success_gain_ci95": [dlo, dhi],
    "hallucination_baseline": base["hallucination_rate"], "hallucination_final": final["hallucination_rate"],
    "p95_ms_baseline": base["p95_ms"], "p95_ms_always_on": always_on["p95_ms"], "p95_ms_final": final["p95_ms"],
    "p95_reduction_vs_always_on": 1 - final["p95_ms"] / always_on["p95_ms"],
    "p95_change_vs_baseline": final["p95_ms"] / base["p95_ms"] - 1,
    "acc_answerable_baseline": base["acc_answerable"], "acc_answerable_final": final["acc_answerable"],
    "r8_p95_ms": r8["p95_ms"], "r8_mean_ms": r8["mean_ms"], "r8_success": r8["success"],
    "r8_p95_reduction_vs_always_on": 1 - r8["p95_ms"] / always_on["p95_ms"],
    "mean_ms_always_on": always_on["mean_ms"], "mean_ms_final": final["mean_ms"],
}
out = {"meta": meta, "headline": headline, "ablation": results, "pareto_test": pareto, "tau_curve_dev": tau_curve, "tau_hi_curve_dev": hi_curve,
       "env": {"python": platform.python_version(), "numpy": np.__version__, "vector_engine": kb_s.vindex.engine,
               "model_latency": "SIMULATED (kassist.llm.SIM_MEDIAN_MS); compute time is measured" if SIM else "MEASURED (Vertex AI / Gemini)", "backend": settings.backend}}
Path(a.out).mkdir(exist_ok=True)
Path(a.out, "results.json").write_text(json.dumps(out, indent=2))
print(json.dumps(headline, indent=2))
