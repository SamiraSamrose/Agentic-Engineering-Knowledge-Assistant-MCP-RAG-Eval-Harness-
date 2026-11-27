"""LLM plumbing: per-query model-call ledger (modelled latency for offline runs, measured for live runs) and the
Gemini-on-Vertex client with timeouts and bounded retries."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field

from .resilience import RetryBudget, retry_call
from .text import estimate_tokens

# Per-call latency medians (ms) used when model calls are modelled (offline backend): the benchmark's latency model.
SIM_MEDIAN_MS = {"embed": 60.0, "expand": 350.0, "rerank": 700.0, "generate": 800.0, "rewrite": 300.0}
SIM_SIGMA = 0.35  # lognormal spread


@dataclass
class CallRecord:
    name: str
    ms: float
    tokens_in: int
    tokens_out: int


@dataclass
class RunContext:
    """Per-query accounting of model calls (modelled when `simulate`, measured otherwise)."""
    seed_key: str
    simulate: bool = True
    calls: list[CallRecord] = field(default_factory=list)
    stages: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)

    def call(self, name: str, text_in: str, text_out: str = "", real_ms: float | None = None) -> float:
        if real_ms is None and self.simulate:
            h = int(hashlib.md5(f"{self.seed_key}|{name}|{len(self.calls)}".encode()).hexdigest()[:8], 16)
            ms = SIM_MEDIAN_MS[name] * math.exp(SIM_SIGMA * random.Random(h).gauss(0, 1))
        else:
            ms = real_ms or 0.0
        self.calls.append(CallRecord(name, ms, estimate_tokens(text_in), estimate_tokens(text_out) if text_out else 40))
        return ms

    @property
    def model_ms(self) -> float:
        return sum(c.ms for c in self.calls)

    @property
    def tokens(self) -> tuple[int, int]:
        return (sum(c.tokens_in for c in self.calls if c.name != "embed"),
                sum(c.tokens_out for c in self.calls if c.name != "embed"))


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_lenient(text: str):
    """Parse model output as JSON: strips markdown fences and surrounding prose (first [ or { to its match)."""
    t = _FENCE.sub("", text.strip()).strip()
    try:
        return json.loads(t)
    except ValueError:
        pass
    starts = [i for i in (t.find("["), t.find("{")) if i >= 0]
    if not starts:
        raise ValueError("no JSON value found in model output")
    start = min(starts)
    closer = "]" if t[start] == "[" else "}"
    end = t.rfind(closer)
    if end <= start:
        raise ValueError("unterminated JSON value in model output")
    return json.loads(t[start:end + 1])


class GeminiClient:
    """Gemini on Vertex AI (google-genai SDK). Requires application-default credentials and GOOGLE_CLOUD_PROJECT."""

    def __init__(self, project: str, location: str, model: str, timeout_s: float = 10.0, max_retries: int = 1,
                 base_delay_s: float = 0.2, budget: RetryBudget | None = None):
        from google import genai
        from google.genai import types
        self.client = genai.Client(vertexai=True, project=project, location=location,
                                   http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.model, self.max_retries, self.base_delay_s = model, max_retries, base_delay_s
        self.budget = budget or RetryBudget()

    def generate(self, prompt: str, json_mode: bool = False, temperature: float = 0.0) -> str:
        from google.genai import types
        cfg = types.GenerateContentConfig(temperature=temperature,
                                          response_mime_type="application/json" if json_mode else "text/plain")
        return retry_call(
            lambda: self.client.models.generate_content(model=self.model, contents=prompt, config=cfg).text or "",
            budget=self.budget, max_retries=self.max_retries, base_delay_s=self.base_delay_s, stage="gemini")

    def generate_json(self, prompt: str):
        return parse_json_lenient(self.generate(prompt, json_mode=True))
