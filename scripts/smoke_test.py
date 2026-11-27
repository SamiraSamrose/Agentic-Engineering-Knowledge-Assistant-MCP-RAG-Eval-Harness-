#!/usr/bin/env python
"""Post-deploy smoke test over MCP HTTP: initialize -> tools/list -> ask. Exit non-zero on any failure.
  python scripts/smoke_test.py https://SERVICE-xyz.a.run.app [--token T] [--id-token]"""
import argparse, json, subprocess, urllib.request

ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("--token"); ap.add_argument("--id-token", action="store_true")
ap.add_argument("--question", default=None, help="default: discover a real service via search_docs")
a = ap.parse_args()
hdr = {"Content-Type": "application/json"}
if a.token: hdr["X-MCP-Token"] = a.token
if a.id_token:
    hdr["Authorization"] = "Bearer " + subprocess.check_output(["gcloud", "auth", "print-identity-token"], text=True).strip()

def rpc(method, params=None, id_=1, notify=False):
    msg = {"jsonrpc": "2.0", "method": method, **({} if notify else {"id": id_}), **({"params": params} if params else {})}
    req = urllib.request.Request(a.url.rstrip("/") + "/mcp", json.dumps(msg).encode(), hdr)
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read()
        return r.status, (json.loads(body) if body else None)

st, init = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "1"}})
assert st == 200 and "tools" in init["result"]["capabilities"], init
assert rpc("notifications/initialized", notify=True)[0] == 202
_, tools = rpc("tools/list", id_=2)
names = {t["name"] for t in tools["result"]["tools"]}; assert "ask_engineering_docs" in names, names
question = a.question
if not question:  # discover a real service so the smoke test works against any corpus
    _, hit = rpc("tools/call", {"name": "search_docs", "arguments": {"query": "owned by team", "k": 1}}, id_=4)
    svc = hit["result"]["structuredContent"]["results"][0]["doc_id"].split("-", 1)[1]
    question = f"Which team owns {svc}?"
_, ans = rpc("tools/call", {"name": "ask_engineering_docs", "arguments": {"question": question}}, id_=3)
out = ans["result"]["structuredContent"]; assert not ans["result"]["isError"] and not out["abstained"], ans
print(json.dumps({"ok": True, "tools": sorted(names), "answer": out["answer"], "abstained": out["abstained"], "ms": round(out["total_ms"])}))
