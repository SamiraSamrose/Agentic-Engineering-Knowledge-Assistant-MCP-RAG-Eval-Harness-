"""Model Context Protocol server core (JSON-RPC 2.0). Transport-agnostic and dependency-free.

Implements: initialize / notifications/initialized / ping / tools/list / tools/call /
resources/templates/list / resources/read.  Stateless (no session id) so Cloud Run can scale out freely.
Targets MCP revisions 2025-06-18, 2025-03-26 and 2024-11-05 (negotiated in `initialize`).
"""
from __future__ import annotations

import hmac
import json
import time
from typing import Any

from . import __version__, obslog
from .metrics import METRICS

log = obslog.get("kassist.mcp")
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
MAX_Q = 2000

TOOLS = [
    {"name": "ask_engineering_docs",
     "description": "Answer a question about internal engineering documentation (runbooks, configs, ADRs, postmortems, ownership). "
                   "Returns a cited answer, or abstains when the corpus does not support one. Use search_docs to browse evidence.",
     "inputSchema": {"type": "object", "properties": {"question": {"type": "string", "maxLength": MAX_Q,
                                                                    "description": "Natural-language question that names the service."}},
                     "required": ["question"], "additionalProperties": False}},
    {"name": "search_docs",
     "description": "Retrieve the most relevant documentation chunks (multi-query hybrid search + rerank) without generating an answer.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "maxLength": MAX_Q}, "k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
         "service": {"type": "string", "description": "Optional exact service name filter, e.g. ledger-sync"}},
         "required": ["query"], "additionalProperties": False}},
    {"name": "get_document",
     "description": "Fetch a full document by id, e.g. runbook-ledger-sync.",
     "inputSchema": {"type": "object", "properties": {"doc_id": {"type": "string", "maxLength": 200}},
                     "required": ["doc_id"], "additionalProperties": False}},
    {"name": "corpus_stats", "description": "Size and configuration of the indexed corpus.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
]


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


def _err(id_, code, message, data=None) -> dict:
    e = {"code": code, "message": message}
    if data is not None:
        e["data"] = data
    return {"jsonrpc": "2.0", "id": id_, "error": e}


def _need_str(args: dict, key: str, maxlen: int = MAX_Q) -> str:
    v = args.get(key)
    if not isinstance(v, str) or not v.strip():
        raise RpcError(INVALID_PARAMS, f"'{key}' must be a non-empty string")
    if len(v) > maxlen:
        raise RpcError(INVALID_PARAMS, f"'{key}' exceeds {maxlen} characters")
    return v.strip()


class McpServer:
    def __init__(self, assistant, auth_token: str = "", allowed_origins: tuple[str, ...] = (),
                 max_body_bytes: int = 1_048_576):
        self.assistant, self.auth_token, self.allowed_origins = assistant, auth_token, allowed_origins
        self.max_body_bytes = max_body_bytes

    # ------------- JSON-RPC dispatch -------------
    def handle_message(self, msg: Any) -> dict | None:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
            return _err(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST, "Invalid JSON-RPC request")
        method, id_, params = msg["method"], msg.get("id"), msg.get("params") or {}
        is_notification = "id" not in msg
        t0 = time.perf_counter()
        try:
            result = self._dispatch(method, params)
            outcome = "ok"
        except RpcError as e:
            outcome, result = "rpc_error", None
            err = _err(id_, e.code, e.message, e.data)
        except Exception as e:  # noqa: BLE001
            obslog.event(log, "mcp_internal_error", level=40, method=method, error=repr(e)[:300])
            outcome, result = "internal_error", None
            err = _err(id_, INTERNAL_ERROR, "Internal error")
        METRICS.inc("ka_mcp_requests_total", method=method, outcome=outcome)
        METRICS.observe("ka_mcp_latency_ms", (time.perf_counter() - t0) * 1000, method=method)
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": id_, "result": result} if outcome == "ok" else err

    def _dispatch(self, method: str, params: dict) -> Any:
        if method == "initialize":
            want = params.get("protocolVersion")
            ver = want if want in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0]
            return {"protocolVersion": ver,
                    "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False, "subscribe": False}},
                    "serverInfo": {"name": "kassist-engineering-docs", "version": __version__},
                    "instructions": "Ask questions about internal engineering docs. Mention the service name explicitly."}
        if method in ("notifications/initialized", "notifications/cancelled"):
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            return self._call_tool(params.get("name"), params.get("arguments") or {})
        if method == "resources/list":
            return {"resources": []}
        if method == "resources/templates/list":
            return {"resourceTemplates": [{"uriTemplate": "kb://doc/{doc_id}", "name": "Engineering document",
                                           "mimeType": "text/markdown"}]}
        if method == "resources/read":
            uri = params.get("uri", "")
            if not uri.startswith("kb://doc/"):
                raise RpcError(INVALID_PARAMS, "unknown resource uri")
            doc = self.assistant.get_document(uri[len("kb://doc/"):])
            if doc is None:
                raise RpcError(-32002, "Resource not found", {"uri": uri})
            return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": doc["text"]}]}
        raise RpcError(METHOD_NOT_FOUND, f"Method not found: {method}")

    def _call_tool(self, name: Any, args: Any) -> dict:
        if not isinstance(args, dict):
            raise RpcError(INVALID_PARAMS, "arguments must be an object")
        if name not in {t["name"] for t in TOOLS}:
            raise RpcError(INVALID_PARAMS, f"Unknown tool: {name}")
        try:
            if name == "ask_engineering_docs":
                out = self.assistant.ask(_need_str(args, "question"))
            elif name == "search_docs":
                k = args.get("k", 5)
                if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 20:
                    raise RpcError(INVALID_PARAMS, "'k' must be an integer in [1, 20]")
                svc = args.get("service")
                if svc is not None and not isinstance(svc, str):
                    raise RpcError(INVALID_PARAMS, "'service' must be a string")
                out = {"results": self.assistant.search(_need_str(args, "query"), k, svc)}
            elif name == "get_document":
                out = self.assistant.get_document(_need_str(args, "doc_id", 200))
                if out is None:
                    return {"content": [{"type": "text", "text": "Document not found"}], "isError": True}
            else:
                out = self.assistant.stats()
        except RpcError:
            raise
        except Exception as e:  # noqa: BLE001 - tool execution errors are reported in-band per the MCP spec
            obslog.event(log, "tool_error", level=40, tool=name, error=repr(e)[:300])
            return {"content": [{"type": "text", "text": f"Tool failed: {type(e).__name__}"}], "isError": True}
        return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "structuredContent": out, "isError": False}

    # ------------- transports -------------
    def handle_http(self, body: bytes, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        h = {k.lower(): v for k, v in headers.items()}
        jh = {"content-type": "application/json"}
        if self.auth_token and not hmac.compare_digest(h.get("x-mcp-token", "").encode(), self.auth_token.encode()):
            return 401, jh, b'{"error":"unauthorized"}'
        origin = h.get("origin")
        if origin and self.allowed_origins and origin not in self.allowed_origins:
            return 403, jh, b'{"error":"origin not allowed"}'  # DNS-rebinding protection per MCP transport guidance
        if len(body) > self.max_body_bytes:
            return 413, jh, b'{"error":"request body too large"}'
        try:
            msg = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return 400, jh, json.dumps(_err(None, PARSE_ERROR, "Parse error")).encode()
        if isinstance(msg, list):  # batches (older protocol revisions)
            outs = [r for r in (self.handle_message(m) for m in msg) if r is not None]
            return (200, jh, json.dumps(outs).encode()) if outs else (202, {}, b"")
        resp = self.handle_message(msg)
        if resp is None:
            return 202, {}, b""
        return 200, jh, json.dumps(resp, ensure_ascii=False).encode()

    def serve_stdio(self, stdin, stdout) -> None:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                stdout.write(json.dumps(_err(None, PARSE_ERROR, "Parse error")) + "\n"); stdout.flush(); continue
            resp = self.handle_message(msg)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
