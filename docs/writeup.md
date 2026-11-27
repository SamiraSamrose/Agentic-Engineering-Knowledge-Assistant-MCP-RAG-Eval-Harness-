# Failing closed: grounding, fallback routing and resilience in an MCP-served RAG assistant

*Short write-up of the ablation in this repository. All numbers are from `results/results.json` (offline components, synthetic corpus,
simulated model-call latency). Re-run with `make bench`.*

## Abstract
Naive RAG over a corpus of near-identical internal documents answers confidently from the wrong entity. We build an MCP-served agentic
RAG pipeline and ablate eight additions on a 3,000-document, 15,000-chunk synthetic engineering corpus with exact ground truth
(900 held-out queries; 300-query dev split for threshold selection). Failure rate falls from 66.9% to 17.2% (paired-bootstrap gain +49.7 pt,
95% CI +46.2 to +53.0). Most of the remaining failures are a deliberately held-out paraphrase category that a lexical system cannot resolve
(ceiling 83.3%). Entity-grounded abstention removes all hallucinations on unanswerable queries (100% → 0%), and stage guards with circuit
breakers keep the service at 80.1% success with 0% errors when every model dependency is down.

## Method
**Corpus.** 600 services × 5 document kinds (runbook, config, ADR, postmortem, ownership), 16 fact types, deterministic by seed.
Difficulty is built in: confusable service names (40×20 recombined word parts), ~50% of fact sentences refer to "it", heavy shared boilerplate.
**Queries.** `direct`, `gloss` (paraphrase from the same synonym group, which tests multi-query expansion), `hard` (paraphrase outside every
group; held out), `unans_fake` (confusable non-existent service), `unans_missing` (real service, absent fact). Dev/test share no (service, fact) pair.
**Scoring.** Success = correct value *and* citation of the gold document (answerable) or abstention (unanswerable). Deterministic rule judge;
an LLM judge (Gemini rubric) with Cohen's kappa agreement is provided for real corpora.
**System.** Rows R0–R8 each add one capability (see README). Thresholds `tau` (answer) and `tau_hi` (early exit) are chosen on dev only.

## Results (test split, n=900)
See the ablation, category and Pareto tables in `results/results.md` (also embedded in the README). Key observations:

1. **Chunking context matters most for retrieval alone**: contextual `Title > Heading` prefixes add +10.8 pt (R0→R1) because many fact
   sentences never name their service.
2. **Hybrid retrieval** adds +6.6 pt (R1→R2); identifiers are rare tokens that dense features blur.
3. **Multi-query is not free**: alone it lowers success by 2.1 pt (R2→R3) because RRF over rewrites dilutes rankings; adding the reranker (R4)
   yields +17.0 pt over R3. The two should be evaluated as a unit.
4. **Abstention is the largest single safety win**: hallucination on unanswerable queries 100% → 0% (R4→R5), at a −0.4 pt cost in accuracy on
   answerable queries (false abstentions).
5. **Fallback** adds +1.1 pt by recovering queries whose gold chunk missed the first-pass context.
6. **Latency**: always-on agentic execution costs +84% p95 over naive RAG (modelled). Confidence-gated early exit alone barely changes p95 (−1.5%)
   because the tail consists of exactly the escalating queries. Routing low-confidence queries about a *known entity* to the deterministic sweep (R8)
   cuts p95 by 47% and mean by 62% against always-on for −0.9 pt success, but depends on entity metadata.
7. **Fault tolerance**: with all three dependencies failing with probability 1.0, the naive baseline errors on 100% of queries; the resilient pipeline
   errors on 0% and succeeds on 80.1%. The circuit breaker reduces embedder calls from 900 to 5.

## Threats to validity
- Synthetic corpus and a glossary shared between the `gloss` category, the rule expander and the extractive generator: `gloss` measures the mechanism,
  not generalisation; `hard` is the held-out probe, and it is 0% for every row by construction of the lexical stack.
- Offline components are stand-ins for Gemini/Vertex; absolute accuracy and latency will differ. Model-call latency is modelled (lognormal, assumed medians).
- Single seed for corpus and eval; CIs capture query sampling noise only, not corpus-generation variance.
- Thresholds were tuned on dev for R6/R7 and reused for R5/R8; R5 may prefer a different `tau`.
- A bug in entity grounding (fail-open for a name sharing one word with the lexicon) was found by a unit test and fixed *after* the first benchmark run; the benchmark was re-run and numbers were unchanged.

## References
See the README. Verify citation details before publishing.
