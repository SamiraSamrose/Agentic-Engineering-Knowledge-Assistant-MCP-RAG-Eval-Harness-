#!/usr/bin/env python
"""Stdlib load test against a deployed /mcp endpoint -> REAL latency percentiles (what the offline numbers model).
  python scripts/loadtest.py URL --n 500 --concurrency 16 [--token T] [--eval data/eval/test.jsonl]"""
import argparse, json, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("--n", type=int, default=300)
ap.add_argument("--concurrency", type=int, default=16); ap.add_argument("--token"); ap.add_argument("--eval", default="data/eval/test.jsonl")
a = ap.parse_args()
qs = [json.loads(l)["question"] for l in open(a.eval)][: a.n]
hdr = {"Content-Type": "application/json", **({"X-MCP-Token": a.token} if a.token else {})}

def one(q):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "ask_engineering_docs", "arguments": {"question": q}}}).encode()
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(urllib.request.Request(a.url.rstrip("/") + "/mcp", body, hdr), timeout=60) as r:
            ok = r.status == 200 and not json.loads(r.read()).get("error")
    except Exception:
        ok = False
    return (time.perf_counter() - t) * 1000, ok

t0 = time.perf_counter()
with ThreadPoolExecutor(a.concurrency) as ex:
    res = list(ex.map(one, qs))
lat = sorted(x for x, _ in res)
pct = lambda p: lat[min(len(lat) - 1, int(p / 100 * len(lat)))]
print(json.dumps({"n": len(res), "errors": sum(not ok for _, ok in res), "rps": round(len(res) / (time.perf_counter() - t0), 1),
                  "p50_ms": round(pct(50)), "p95_ms": round(pct(95)), "p99_ms": round(pct(99)), "mean_ms": round(statistics.mean(lat))}))
