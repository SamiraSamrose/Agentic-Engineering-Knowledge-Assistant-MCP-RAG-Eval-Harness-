# On-call runbook: kassist-mcp

**Service**: MCP server (`POST /mcp`) + RAG pipeline on Cloud Run. Depends on Vertex AI (Gemini, embeddings) and Firestore (query log; non-critical).
**SLOs (proposed)**: availability 99.5% of `tools/call` return a non-error; p95 `ask_engineering_docs` < 4 s; abstain ratio 20–40% on production traffic.
**Dashboards**: `deploy/grafana/dashboard.json`. **Alerts**: `deploy/alerts.yml`. **Logs**: Cloud Logging, JSON, correlate by `request_id`.

## First 5 minutes
1. `curl $URL/healthz`, then `python scripts/smoke_test.py $URL --id-token`. Is it a total outage or a degradation?
2. Dashboard: outcome split (answered / abstained / error), p95, stage-failure panel.
3. Recent deploy? `gcloud run revisions list --service kassist-mcp --region $REGION`. If it started with a deploy: **roll back** (below) first, investigate second.

## High error rate
`outcome="error"` means an exception escaped every guard (guards should make this ~0). Query logs: `severity=ERROR` + `request_id`.
- Look at `stage_failure` events (field `stage`, `error`). Likelihood order: Vertex quota/5xx, malformed corpus after a re-index, memory OOM (Cloud Run restarts show as 503).
- OOM: raise `--memory`, or reduce corpus per instance. Roll back if recent deploy.

## Dependency degraded
Alerts `KassistDependencyDegraded` / `KassistBreakerOpen`. The service is still answering: stages fail soft (expand → original query, rerank → fused order, dense → BM25 + entity sweep). Measured (fault-injection, total outage of all three dependencies): ~80% success, 0% errors, but no multi-query / rerank quality.
- Check Vertex AI status and quota (`aiplatform.googleapis.com` 429s). Request quota increase or lower `--max-instances`/concurrency.
- Breaker half-opens every 15 s; it recovers on its own when the dependency does. No action needed once the alert clears.

## Abstain spike
More abstentions than the 20–40% band. Causes: (a) users asking about services not in the corpus (check `reason=ungrounded_entity` in logs); (b) a bad corpus/index update (check the `assistant_ready` log for doc/chunk counts vs expected); (c) embedding model changed without re-indexing (vectors from different models: **never mix**); (d) `KA_TAU_ANSWER` mis-set.
- Compare `reason` histogram: `low_confidence`/`fallback_failed` up → retrieval/index problem; `ungrounded_entity` up → traffic mix or stale entity lexicon (new services not indexed).
- Re-index and redeploy; verify with `python scripts/benchmark.py` on a golden set.

## Latency
p95 high but no errors: check whether `escalated` paths (expand+rerank) dominate (log `path`). Vertex latency regression → temporarily set `route_entity` behaviour (default) and consider lowering `KA_TAU_EARLY_EXIT`. Cold starts: keep `--min-instances 1`, `--cpu-boost`.

## Rollback
```bash
gcloud run revisions list --service kassist-mcp --region $REGION
gcloud run services update-traffic kassist-mcp --region $REGION --to-revisions=<PREVIOUS_REVISION>=100
```
## Rotate the optional app token
Update `MCP_AUTH_TOKEN` (Secret Manager recommended) and redeploy. Prefer Cloud Run IAM (`--no-allow-unauthenticated`) for real deployments.

## Escalation
Owner team: platform-ml. Vertex AI incidents: Google Cloud support. Page the secondary if error rate stays > 2% for 15 min after rollback.
