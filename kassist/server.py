"""HTTP entry point for Cloud Run:  uvicorn kassist.server:app  (Streamable-HTTP-style POST /mcp, JSON responses)."""
from __future__ import annotations

from . import obslog
from .app import build_assistant
from .config import Settings
from .mcp_core import McpServer
from .metrics import METRICS
from .store import make_sink


def create_app(server: McpServer | None = None):
    from fastapi import FastAPI, Request, Response
    from fastapi.concurrency import run_in_threadpool

    s = Settings()
    obslog.setup(s.log_level)
    if server is None:
        sink = make_sink(s.sink, s.firestore_collection)
        server = McpServer(build_assistant(s, sink=sink), s.auth_token, s.origins, s.max_body_bytes)
    app = FastAPI(title="kassist MCP server", docs_url=None, redoc_url=None)

    @app.post("/mcp")
    async def mcp(request: Request) -> Response:
        body = await request.body()
        status, headers, out = await run_in_threadpool(server.handle_http, body, dict(request.headers))
        return Response(content=out, status_code=status, headers=headers)

    @app.get("/mcp")
    async def mcp_get() -> Response:  # no server-initiated SSE stream in this stateless server
        return Response(status_code=405, headers={"Allow": "POST"})

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        return {"status": "ready", **server.assistant.stats()}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(METRICS.render(), media_type="text/plain; version=0.0.4")

    return app


def __getattr__(name):  # lazy: importing kassist.server must not require fastapi / build the KB
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
