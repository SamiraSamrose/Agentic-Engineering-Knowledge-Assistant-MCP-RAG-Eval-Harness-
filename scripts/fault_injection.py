#!/usr/bin/env python
"""Fault injection: dependencies (embedder / expander / reranker) fail with probability p.
Compares the naive baseline (no degradation) with the resilient full pipeline (stage guards + circuit breakers)."""
import json, sys, logging
logging.getLogger('kassist').setLevel(logging.CRITICAL)  # keep benchmark output readable
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kassist.chunking import FixedWindowChunker, StructureChunker
from kassist.corpus import load_docs
from kassist.embeddings import HashingEmbedder
from kassist.evals.bench import run_queries, summarize
from kassist.evals.dataset import load_eval
from kassist.evals.faults import FlakyEmbedder, FlakyExpander, FlakyReranker
from kassist.expand import RuleExpander
from kassist.kb import KnowledgeBase
from kassist.pipeline import Pipeline, ablation_configs
from kassist.rerank import LexicalReranker

res = json.loads(Path("results/results.json").read_text())
tau, tau_hi = res["headline"]["tau"], res["headline"]["tau_hi"]
docs, test = load_docs("data/corpus/docs.jsonl"), load_eval("data/eval", "test")
emb = HashingEmbedder(1024)
kbs = {"fixed": KnowledgeBase(docs, FixedWindowChunker(80), emb, "data/cache"),
       "structure": KnowledgeBase(docs, StructureChunker(), emb, "data/cache")}
cfgs = {c.name[:2]: (replace(c, tau=tau, tau_hi=tau_hi), ch) for c, ch in ablation_configs(tau, tau_hi)}

out = []
for p in (0.0, 0.1, 0.3, 0.5, 1.0):
    for label in ("R0", "R7"):
        cfg, ch = cfgs[label]
        kb = kbs[ch]
        pipe = Pipeline(kb, cfg)
        pipe.embedder = fe = FlakyEmbedder(kb.embedder, p, 1)
        pipe.expander = fx = FlakyExpander(RuleExpander(), p, 2)
        pipe.reranker = fr = FlakyReranker(LexicalReranker(), p, 3)
        s = summarize(run_queries(pipe, test, kb))
        out.append({"p_fail": p, "pipeline": label, "success": s["success"], "error_rate": s["error_rate"],
                    "degraded_rate": s["degraded_rate"], "p95_ms": s["p95_ms"],
                    "embedder_calls": fe.calls, "embedder_faults": fe.faults, "expander_calls": fx.calls, "reranker_calls": fr.calls})
        print(out[-1], flush=True)
Path("results/faults.json").write_text(json.dumps(out, indent=2))
