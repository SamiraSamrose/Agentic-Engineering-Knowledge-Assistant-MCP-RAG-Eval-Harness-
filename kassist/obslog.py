"""Structured JSON logging with a per-request correlation id (Cloud Logging friendly)."""
from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
import uuid

request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "severity": record.levelname,  # Cloud Logging reads "severity"
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id.get(),
        }
        payload.update(getattr(record, "fields", {}) or {})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup(level: str = "INFO", stream=None) -> logging.Logger:
    log = logging.getLogger("kassist")
    log.setLevel(level)
    log.handlers.clear()
    h = logging.StreamHandler(stream or sys.stderr)  # stderr: stdout is reserved for MCP stdio frames
    h.setFormatter(JsonFormatter())
    log.addHandler(h)
    log.propagate = False
    return log


def new_request_id() -> str:
    rid = uuid.uuid4().hex[:12]
    request_id.set(rid)
    return rid


def get(name: str = "kassist") -> logging.Logger:
    return logging.getLogger(name)


def event(log: logging.Logger, msg: str, level: int = logging.INFO, **fields) -> None:
    log.log(level, msg, extra={"fields": fields})
