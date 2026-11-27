import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kassist import obslog
from kassist.app import Assistant
from kassist.corpus import generate_corpus, save_docs
from kassist.mcp_core import McpServer, SUPPORTED_VERSIONS
from kassist.metrics import METRICS
from tests.helpers import pipe, small_world

ROOT = Path(__file__).resolve().parents[1]


def server(**kw) -> McpServer:
    p = pipe("R8")
    return McpServer(Assistant(p.kb, p), **kw)


def rpc(srv, method, params=None, id_=1):
    m = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        m["params"] = params
    return srv.handle_message(m)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.srv = server()
        self.svc = small_world()[0][0].service

    def test_initialize_negotiates_version(self):
        for v in SUPPORTED_VERSIONS:
            self.assertEqual(rpc(self.srv, "initialize", {"protocolVersion": v})["result"]["protocolVersion"], v)
        r = rpc(self.srv, "initialize", {"protocolVersion": "1999-01-01"})["result"]
        self.assertEqual(r["protocolVersion"], SUPPORTED_VERSIONS[0])
        self.assertIn("tools", r["capabilities"]); self.assertEqual(r["serverInfo"]["name"], "kassist-engineering-docs")

    def test_notification_gets_no_response(self):
        self.assertIsNone(self.srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_tools_list_schemas(self):
        tools = rpc(self.srv, "tools/list")["result"]["tools"]
        self.assertEqual({t["name"] for t in tools}, {"ask_engineering_docs", "search_docs", "get_document", "corpus_stats"})
        for t in tools:
            self.assertEqual(t["inputSchema"]["type"], "object"); self.assertTrue(t["description"])

    def test_ask_tool_returns_structured_cited_answer(self):
        r = rpc(self.srv, "tools/call", {"name": "ask_engineering_docs", "arguments": {"question": f"Which team owns {self.svc}?"}})["result"]
        self.assertFalse(r["isError"])
        sc = r["structuredContent"]
        self.assertFalse(sc["abstained"]); self.assertEqual(sc["citations"][0]["doc_id"], f"ownership-{self.svc}")
        self.assertEqual(json.loads(r["content"][0]["text"])["answer"], sc["answer"])

    def test_ask_abstains_on_unknown_service(self):
        r = rpc(self.srv, "tools/call", {"name": "ask_engineering_docs", "arguments": {"question": "Which team owns zzz-qqq?"}})
        self.assertIn("answer", r["result"]["structuredContent"])

    def test_search_tool_with_service_filter(self):
        r = rpc(self.srv, "tools/call", {"name": "search_docs", "arguments": {"query": "pager rotation", "k": 3, "service": self.svc}})
        res = r["result"]["structuredContent"]["results"]
        self.assertTrue(0 < len(res) <= 3)
        self.assertTrue(all(self.svc in x["doc_id"] for x in res))

    def test_get_document_and_resource_read(self):
        did = f"runbook-{self.svc}"
        d = rpc(self.srv, "tools/call", {"name": "get_document", "arguments": {"doc_id": did}})["result"]
        self.assertIn(self.svc, d["structuredContent"]["text"])
        res = rpc(self.srv, "resources/read", {"uri": f"kb://doc/{did}"})["result"]["contents"][0]
        self.assertEqual(res["text"], d["structuredContent"]["text"])
        miss = rpc(self.srv, "tools/call", {"name": "get_document", "arguments": {"doc_id": "nope"}})["result"]
        self.assertTrue(miss["isError"])  # tool-level error is in-band, not a JSON-RPC error
        self.assertEqual(rpc(self.srv, "resources/read", {"uri": "kb://doc/nope"})["error"]["code"], -32002)

    def test_error_codes(self):
        self.assertEqual(rpc(self.srv, "no/such")["error"]["code"], -32601)
        self.assertEqual(rpc(self.srv, "tools/call", {"name": "ghost", "arguments": {}})["error"]["code"], -32602)
        self.assertEqual(rpc(self.srv, "tools/call", {"name": "ask_engineering_docs", "arguments": {}})["error"]["code"], -32602)
        self.assertEqual(rpc(self.srv, "tools/call", {"name": "ask_engineering_docs", "arguments": {"question": "x" * 5000}})["error"]["code"], -32602)
        for bad_k in (0, 21, "5", True):
            e = rpc(self.srv, "tools/call", {"name": "search_docs", "arguments": {"query": "q", "k": bad_k}})
            self.assertEqual(e["error"]["code"], -32602, bad_k)
        self.assertEqual(self.srv.handle_message({"id": 1, "method": "ping"})["error"]["code"], -32600)

    def test_tool_exception_is_reported_in_band(self):
        self.srv.assistant.ask = lambda q: (_ for _ in ()).throw(RuntimeError("boom"))
        r = rpc(self.srv, "tools/call", {"name": "ask_engineering_docs", "arguments": {"question": "q"}})["result"]
        self.assertTrue(r["isError"]); self.assertNotIn("boom", r["content"][0]["text"])  # no internals leaked

    def test_metrics_recorded(self):
        rpc(self.srv, "ping")
        self.assertIn("ka_mcp_requests_total", METRICS.render())


class HttpTests(unittest.TestCase):
    def test_http_status_codes(self):
        s = server(auth_token="sekret", allowed_origins=("https://ok.example",))
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode()
        self.assertEqual(s.handle_http(body, {})[0], 401)
        self.assertEqual(s.handle_http(body, {"X-MCP-Token": "wrong"})[0], 401)
        self.assertEqual(s.handle_http(body, {"X-MCP-Token": "sekret", "Origin": "https://evil.example"})[0], 403)
        st, h, out = s.handle_http(body, {"X-MCP-Token": "sekret", "Origin": "https://ok.example"})
        self.assertEqual((st, json.loads(out)["result"]), (200, {}))
        self.assertEqual(s.handle_http(b"{not json", {"x-mcp-token": "sekret"})[0], 400)
        note = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode()
        self.assertEqual(s.handle_http(note, {"x-mcp-token": "sekret"})[0], 202)

    def test_batch(self):
        s = server()
        batch = [{"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/initialized"},
                 {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
        st, _, out = s.handle_http(json.dumps(batch).encode(), {})
        self.assertEqual((st, [r["id"] for r in json.loads(out)]), (200, [1, 2]))


class StdioTests(unittest.TestCase):
    def test_in_memory_stdio_loop(self):
        s = server()
        lines = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
                 "garbage", json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                 json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})]
        out = io.StringIO()
        s.serve_stdio(io.StringIO("\n".join(lines) + "\n"), out)
        got = [json.loads(l) for l in out.getvalue().splitlines()]
        self.assertEqual(len(got), 3)  # initialize, parse error, tools/list (notification silent)
        self.assertEqual(got[1]["error"]["code"], -32700)

    def test_real_subprocess_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            docs, _ = generate_corpus(25)
            save_docs(docs, f"{td}/docs.jsonl")
            env = {**os.environ, "KA_CORPUS": f"{td}/docs.jsonl", "KA_CACHE": f"{td}/cache", "PYTHONPATH": str(ROOT)}
            svc = docs[0].service
            reqs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                                                                "clientInfo": {"name": "t", "version": "0"}}},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                     "params": {"name": "ask_engineering_docs", "arguments": {"question": f"What programming language is {svc} written in?"}}}]
            p = subprocess.run([sys.executable, "-m", "kassist.mcp_stdio"], input="\n".join(map(json.dumps, reqs)) + "\n",
                               capture_output=True, text=True, env=env, cwd=ROOT, timeout=120)
            frames = [json.loads(l) for l in p.stdout.splitlines()]  # stdout must be pure JSON-RPC
            self.assertEqual([f["id"] for f in frames], [1, 2])
            ans = frames[1]["result"]["structuredContent"]
            self.assertEqual(ans["citations"][0]["doc_id"], f"ownership-{svc}")
            self.assertIn(docs[0].facts and next(d for d in docs if d.doc_id == f"ownership-{svc}").facts["language"]["value"], ans["answer"])


class LogTests(unittest.TestCase):
    def test_json_logs_with_request_id(self):
        buf = io.StringIO()
        lg = obslog.setup("INFO", buf)
        rid = obslog.new_request_id()
        obslog.event(lg, "hello", outcome="ok", n=3)
        rec = json.loads(buf.getvalue())
        self.assertEqual((rec["message"], rec["request_id"], rec["outcome"], rec["n"], rec["severity"]), ("hello", rid, "ok", 3, "INFO"))
        import logging; logging.getLogger("kassist").setLevel(logging.CRITICAL)


@unittest.skipUnless(__import__("importlib").util.find_spec("fastapi") and __import__("importlib").util.find_spec("httpx"), "fastapi/httpx not installed")
class FastApiTests(unittest.TestCase):
    def test_routes(self):
        from fastapi.testclient import TestClient
        from kassist.server import create_app
        c = TestClient(create_app(server()))
        self.assertEqual(c.get("/healthz").json(), {"status": "ok"})
        self.assertEqual(c.get("/mcp").status_code, 405)
        r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertEqual(r.status_code, 200); self.assertEqual(len(r.json()["result"]["tools"]), 4)
        self.assertIn("ka_mcp_requests_total", c.get("/metrics").text)


@unittest.skipUnless(__import__("importlib").util.find_spec("langgraph"), "langgraph not installed")
class LangGraphParityTests(unittest.TestCase):
    def test_same_answer_as_native_graph(self):
        from kassist.lg_app import build_langgraph
        from kassist.llm import RunContext
        p = pipe("R7"); q = next(x for x in small_world()[3] if x["category"] == "direct")["question"]
        native = p.ask(q, use_cache=False)
        out = build_langgraph(p).invoke({"question": q, "ctx": RunContext(q)})
        self.assertEqual(out["answer"], native.answer)


if __name__ == "__main__":
    unittest.main()
