# Seed issues (create these in the tracker)
| # | Title | Why |
|---|---|---|
| 1 | Run real-model ablation (`KA_BACKEND=gemini`) and publish measured latency | Replace simulated latency; unblock the p95 claim |
| 2 | Add recency/supersession metadata to the grader | Stale vs current doc conflicts are unhandled |
| 3 | Sentence-level verification (cross-encoder or LLM) for boilerplate-mimic errors | ~4% of confident first-pass answers wrong on dev |
| 4 | Prompt-injection hardening for the Gemini generator path | Untrusted corpus text |
| 5 | Swap hand-rolled protocol layer for the official MCP SDK (behind the same tests) | Track spec revisions |
| 6 | LLM-generated query expansion evaluated on the `hard` split | Held-out category is 0% for lexical stack |
| 7 | Entity extraction beyond hyphenated service names | Grounding relies on a lexicon |
| 8 | Multi-instance cache (Memorystore) and cache-hit metrics in dashboard | Only in-process LRU today |
| 9 | Load the Grafana dashboard against a live Managed Prometheus and tune alert thresholds | Thresholds are proposals |
| 10 | Multi-seed corpus generation to report variance across corpora | Single-seed CIs |
