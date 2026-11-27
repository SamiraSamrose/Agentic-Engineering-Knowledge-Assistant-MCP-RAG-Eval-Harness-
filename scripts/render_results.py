#!/usr/bin/env python
"""Render results/results.md (tables used in README / write-up) from results.json + faults.json."""
import json
from pathlib import Path

R = json.loads(Path("results/results.json").read_text())
F = json.loads(Path("results/faults.json").read_text())
H, M = R["headline"], R["meta"]
pc = lambda x: f"{100 * x:.1f}%"
L = []
L += [f"Corpus: **{M['docs']:,} docs / {M['words']:,} words / {H['n_chunks']:,} chunks** (sha256 `{M['corpus_sha256'][:12]}`). "
      f"Test set: **{H['n_test_queries']} queries** (held out; thresholds tuned on a disjoint 300-query dev split: "
      f"tau={H['tau']}, tau_hi={H['tau_hi']}).", ""]
L += ["### Ablation (each row adds one capability)", "",
      "| Config | Success | 95% CI | Acc. (answerable) | Hallucination (unanswerable) | hit@5 | p50 ms | p95 ms | tokens/q |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for s in R["ablation"]:
    lo, hi = s["success_ci95"]
    L.append(f"| {s['config']} | {pc(s['success'])} | {pc(lo)}–{pc(hi)} | {pc(s['acc_answerable'])} | {pc(s['hallucination_rate'])} | "
             f"{pc(s['hit@5'])} | {s['p50_ms']:.0f} | {s['p95_ms']:.0f} | {s['tokens_per_q']:.0f} |")
L += ["", "Success = correct+cited answer (answerable) or abstention (unanswerable). Latency = measured compute + **simulated** model-call time.", ""]
cats = sorted({c for s in R["ablation"] for c in s["by_category"]})
L += ["### Success by question category", "", "| Config | " + " | ".join(cats) + " |", "|---|" + "---:|" * len(cats)]
for s in R["ablation"]:
    L.append(f"| {s['config']} | " + " | ".join(pc(s["by_category"][c]) for c in cats) + " |")
L += ["", "### Early-exit Pareto (test split; reported, not used for selection)", "",
      "| Variant | tau_hi | Success | mean ms | p50 ms | p95 ms | escalation |", "|---|---:|---:|---:|---:|---:|---:|"]
for p in R["pareto_test"]:
    L.append(f"| {p['variant']} | {p['tau_hi']} | {pc(p['success'])} | {p['mean_ms']:.0f} | {p['p50_ms']:.0f} | {p['p95_ms']:.0f} | {pc(p['escalation_rate'])} |")
L += ["", "### Fault injection (embedder, expander and reranker each fail with probability p)", "",
      "| p(fail) | Pipeline | Success | Errors (HTTP-500 equivalent) | Degraded | p95 ms | Embedder calls |", "|---:|---|---:|---:|---:|---:|---:|"]
for f in F:
    name = "naive baseline (R0)" if f["pipeline"] == "R0" else "full resilient (R7)"
    L.append(f"| {f['p_fail']} | {name} | {pc(f['success'])} | {pc(f['error_rate'])} | {pc(f['degraded_rate'])} | {f['p95_ms']:.0f} | {f['embedder_calls']} |")
L += ["", "### Headline", "",
      f"- Failure rate {pc(H['failure_rate_baseline'])} → {pc(H['failure_rate_final'])} ({pc(H['failure_reduction_rel'])} relative reduction); "
      f"paired-bootstrap success gain {pc(H['success_gain_abs'])} (95% CI {pc(H['success_gain_ci95'][0])}–{pc(H['success_gain_ci95'][1])}).",
      f"- Accuracy on answerable queries {pc(H['acc_answerable_baseline'])} → {pc(H['acc_answerable_final'])}; hallucination on unanswerable "
      f"{pc(H['hallucination_baseline'])} → {pc(H['hallucination_final'])}.",
      f"- p95 (modelled): baseline {H['p95_ms_baseline']:.0f} ms, always-on agentic {H['p95_ms_always_on']:.0f} ms, R7 {H['p95_ms_final']:.0f} ms, "
      f"R8 {H['r8_p95_ms']:.0f} ms ({pc(H['r8_p95_reduction_vs_always_on'])} below always-on)."]
Path("results/results.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
