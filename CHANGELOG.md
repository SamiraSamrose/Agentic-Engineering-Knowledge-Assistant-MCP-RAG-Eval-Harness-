# Changelog
Format: Keep a Changelog; semver tags.

## [1.0.0]
### Added
- Production assets: Dockerfile, Cloud Run deploy script, smoke and load-test scripts, dev HTTP server, GitHub Actions CI (tests, benchmark regression gate, docker smoke) and CD (WIF deploy + rollback).
- Observability: Prometheus metrics, JSON logs with request ids, Grafana dashboard, alert rules, runbook.
- Docs: README (architecture, design decisions, failure modes, results), write-up, dataset card.
- `kassist.factory`: single switch between offline and Gemini/Vertex backends; benchmark runs unchanged against Gemini.
- Stage time budgets (embed 2 s / expand 5 s / rerank 8 s / generate 10 s) via `resilience.run_with_timeout`, whole-request deadline (30 s) with cut-over to `abstain`, bounded SDK retries (≤1, 429/503 only, jittered backoff, 10% retry budget), generate-stage breaker with extractive degradation, measured per-stage model time for live runs, lenient JSON parsing and validated LLM expander output, constant-time token compare and request-body limit on HTTP, `.env.example` and a configuration reference.
### Changed
- Entity grounding fails closed (see 0.3.0 fix).

## [0.3.0]
### Added
- MCP server core (initialize/ping/tools/resources), stdio + HTTP transports, FastAPI app, Firestore/JSONL sinks, LangGraph adapter, 51 tests.
### Fixed
- **Fail-open entity grounding**: a non-existent service sharing only one word with the corpus lexicon (`audit-monitor`) was answered from another service. Found by `test_headline_regression_guard`; regression test added.
- Test assumption that per-query simulated latency is comparable across pipelines (it is not); now asserts on the route taken.

## [0.2.0]
### Added
- Evaluation-dataset pipeline (5 categories, dev/test split), rule judge + LLM judge + kappa, ablation R0–R8, tuned thresholds on dev, bootstrap CIs, early-exit Pareto, fault-injection harness.
### Changed
- Routers made pure (decisions moved into nodes) so nodes are LangGraph-compatible; benchmark unchanged.
- Fallback no longer incurs a model call when an entity filter is available; fallback context puts the evidence chunk first.

## [0.1.0]
### Added
- Synthetic corpus generator (3,000 docs), chunkers (fixed, structure+prefix, LLM with validated fallback), BM25 + vector index, RRF, query analysis, graph engine, agentic pipeline.
### Fixed
- Hashing embedder produced NaN when signed collisions cancelled to zero.
