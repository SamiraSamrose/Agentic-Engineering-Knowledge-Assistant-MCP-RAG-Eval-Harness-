#!/usr/bin/env python
"""Zero-dependency dev server exposing the same /mcp, /healthz, /metrics contract as kassist.server (FastAPI).
For local development and for exercising smoke/load scripts where FastAPI is not installed. NOT for production."""
import logging, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kassist.app import build_assistant
from kassist.config import Settings
from kassist.mcp_core import McpServer
from kassist.metrics import METRICS

logging.getLogger("kassist").setLevel(logging.CRITICAL)
srv = McpServer(build_assistant(Settings()), os.environ.get("MCP_AUTH_TOKEN", ""))

class H(BaseHTTPRequestHandler):
    def _send(self, code, body=b"", ctype="application/json", extra=None):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.path != "/mcp": return self._send(404)
        n = int(self.headers.get("Content-Length", 0))
        code, hdrs, out = srv.handle_http(self.rfile.read(n), dict(self.headers))
        self._send(code, out, hdrs.get("content-type", "application/json"))
    def do_GET(self):
        if self.path == "/healthz": return self._send(200, b'{"status":"ok"}')
        if self.path == "/metrics": return self._send(200, METRICS.render().encode(), "text/plain; version=0.0.4")
        if self.path == "/mcp": return self._send(405, b"", extra={"Allow": "POST"})
        self._send(404)
    def log_message(self, *a): pass

port = int(os.environ.get("PORT", 8080))
print(f"dev server on :{port}", flush=True)
ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
