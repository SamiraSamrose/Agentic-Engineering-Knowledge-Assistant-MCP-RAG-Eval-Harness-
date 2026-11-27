Corpus: **3,000 docs / 485,872 words / 15,000 chunks** (sha256 `cb2a5d219bc9`). Test set: **900 queries** (held out; thresholds tuned on a disjoint 300-query dev split: tau=0.4, tau_hi=0.9).

### Ablation (each row adds one capability)

| Config | Success | 95% CI | Acc. (answerable) | Hallucination (unanswerable) | hit@5 | p50 ms | p95 ms | tokens/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 baseline (naive RAG) | 33.1% | 30.0%–36.1% | 39.7% | 100.0% | 46.4% | 850 | 1474 | 399 |
| R1 +structure chunks w/ context prefix | 43.9% | 40.7%–47.1% | 52.7% | 100.0% | 60.1% | 852 | 1475 | 285 |
| R2 +hybrid BM25 (RRF) | 50.4% | 47.1%–53.7% | 60.5% | 100.0% | 69.2% | 852 | 1475 | 296 |
| R3 +multi-query | 48.3% | 45.1%–51.6% | 58.0% | 100.0% | 66.7% | 1243 | 1876 | 321 |
| R4 +rerank | 65.3% | 62.0%–68.4% | 78.4% | 100.0% | 86.4% | 2028 | 2796 | 1249 |
| R5 +grounding/abstain | 81.7% | 79.0%–84.2% | 78.0% | 0.0% | 86.4% | 1766 | 2716 | 1055 |
| R6 +fallback route | 82.8% | 80.2%–85.2% | 79.3% | 0.0% | 85.1% | 1774 | 2717 | 1058 |
| R7 +adaptive early-exit (full) | 82.8% | 80.2%–85.2% | 79.3% | 0.0% | 85.1% | 1620 | 2677 | 924 |
| R8 +entity-routed fallback (needs metadata) | 81.9% | 79.3%–84.4% | 78.3% | 0.0% | 83.9% | 702 | 1438 | 187 |

Success = correct+cited answer (answerable) or abstention (unanswerable). Latency = measured compute + **simulated** model-call time.

### Success by question category

| Config | direct | gloss | hard | unans_fake | unans_missing |
|---|---:|---:|---:|---:|---:|
| R0 baseline (naive RAG) | 48.0% | 48.0% | 6.7% | 0.0% | 0.0% |
| R1 +structure chunks w/ context prefix | 78.7% | 52.0% | 2.0% | 0.0% | 0.0% |
| R2 +hybrid BM25 (RRF) | 90.0% | 60.0% | 2.7% | 0.0% | 0.0% |
| R3 +multi-query | 81.3% | 62.7% | 2.0% | 0.0% | 0.0% |
| R4 +rerank | 99.3% | 95.7% | 2.0% | 0.0% | 0.0% |
| R5 +grounding/abstain | 99.3% | 95.7% | 0.0% | 100.0% | 100.0% |
| R6 +fallback route | 99.7% | 98.7% | 0.0% | 100.0% | 100.0% |
| R7 +adaptive early-exit (full) | 99.7% | 98.7% | 0.0% | 100.0% | 100.0% |
| R8 +entity-routed fallback (needs metadata) | 100.0% | 95.7% | 0.0% | 100.0% | 100.0% |

### Early-exit Pareto (test split; reported, not used for selection)

| Variant | tau_hi | Success | mean ms | p50 ms | p95 ms | escalation |
|---|---:|---:|---:|---:|---:|---:|
| R7 | 0.6 | 80.4% | 1099 | 1023 | 2238 | 38.9% |
| R8 | 0.6 | 80.2% | 630 | 700 | 1435 | 0.0% |
| R7 | 0.7 | 80.4% | 1099 | 1022 | 2242 | 38.9% |
| R8 | 0.7 | 80.2% | 631 | 700 | 1437 | 0.0% |
| R7 | 0.8 | 82.4% | 1296 | 1174 | 2521 | 54.8% |
| R8 | 0.8 | 82.2% | 631 | 701 | 1435 | 0.0% |
| R7 | 0.9 | 82.8% | 1566 | 1624 | 2679 | 77.7% |
| R8 | 0.9 | 81.9% | 631 | 701 | 1437 | 0.0% |
| R7 | 1.1 | 82.8% | 1725 | 1820 | 2764 | 91.7% |
| R8 | 1.1 | 81.9% | 632 | 703 | 1438 | 0.0% |

### Fault injection (embedder, expander and reranker each fail with probability p)

| p(fail) | Pipeline | Success | Errors (HTTP-500 equivalent) | Degraded | p95 ms | Embedder calls |
|---:|---|---:|---:|---:|---:|---:|
| 0.0 | naive baseline (R0) | 33.1% | 0.0% | 0.0% | 1474 | 900 |
| 0.0 | full resilient (R7) | 82.8% | 0.0% | 0.0% | 2674 | 1524 |
| 0.1 | naive baseline (R0) | 30.2% | 9.9% | 0.0% | 1456 | 900 |
| 0.1 | full resilient (R7) | 82.7% | 0.0% | 26.1% | 2661 | 1524 |
| 0.3 | naive baseline (R0) | 24.3% | 28.1% | 0.0% | 1414 | 900 |
| 0.3 | full resilient (R7) | 81.0% | 0.0% | 77.4% | 2286 | 690 |
| 0.5 | naive baseline (R0) | 18.8% | 47.0% | 0.0% | 1294 | 900 |
| 0.5 | full resilient (R7) | 80.8% | 0.0% | 91.4% | 1954 | 28 |
| 1.0 | naive baseline (R0) | 0.0% | 100.0% | 0.0% | 106 | 900 |
| 1.0 | full resilient (R7) | 80.1% | 0.0% | 91.7% | 1343 | 5 |

### Headline

- Failure rate 66.9% → 17.2% (74.3% relative reduction); paired-bootstrap success gain 49.7% (95% CI 46.2%–53.0%).
- Accuracy on answerable queries 39.7% → 79.3%; hallucination on unanswerable 100.0% → 0.0%.
- p95 (modelled): baseline 1474 ms, always-on agentic 2717 ms, R7 2677 ms, R8 1438 ms (47.1% below always-on).
