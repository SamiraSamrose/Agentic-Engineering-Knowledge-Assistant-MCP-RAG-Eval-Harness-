"""Settings, read from the environment so the same image runs locally, in CI and on Cloud Run.

Every option is documented in `.env.example`. Defaults match the operating targets in the technical specification.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _i(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _s(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # --- backend selection -------------------------------------------------------------------------------------
    backend: str = field(default_factory=lambda: _s("KA_BACKEND", "offline"))            # offline | gemini
    chunker: str = field(default_factory=lambda: _s("KA_CHUNKER", "structure"))          # structure | llm (llm needs gemini)
    # --- corpus / cache ----------------------------------------------------------------------------------------
    corpus_path: str = field(default_factory=lambda: _s("KA_CORPUS", "data/corpus/docs.jsonl"))
    cache_dir: str = field(default_factory=lambda: _s("KA_CACHE", "data/cache"))
    response_cache_size: int = field(default_factory=lambda: _i("KA_CACHE_SIZE", 2048))
    # --- GCP / models (model IDs change over time: verify in the Vertex AI model garden) ----------------------------
    gcp_project: str = field(default_factory=lambda: _s("GOOGLE_CLOUD_PROJECT", ""))
    gcp_location: str = field(default_factory=lambda: _s("GOOGLE_CLOUD_LOCATION", "us-central1"))
    gemini_model: str = field(default_factory=lambda: _s("KA_GEMINI_MODEL", "gemini-2.5-flash"))
    embed_model: str = field(default_factory=lambda: _s("KA_EMBED_MODEL", "text-embedding-005"))
    firestore_collection: str = field(default_factory=lambda: _s("KA_FIRESTORE_COLLECTION", "kassist_queries"))
    sink: str = field(default_factory=lambda: _s("KA_SINK", "none"))                     # firestore | jsonl | none
    # --- security ----------------------------------------------------------------------------------------------
    auth_token: str = field(default_factory=lambda: _s("MCP_AUTH_TOKEN", ""))
    allowed_origins: str = field(default_factory=lambda: _s("MCP_ALLOWED_ORIGINS", ""))  # comma separated
    max_body_bytes: int = field(default_factory=lambda: _i("MCP_MAX_BODY_BYTES", 1_048_576))
    # --- pipeline thresholds (tuned on the dev split; see scripts/benchmark.py) ---------------------------------------
    tau_answer: float = field(default_factory=lambda: _f("KA_TAU_ANSWER", 0.45))
    tau_early_exit: float = field(default_factory=lambda: _f("KA_TAU_EARLY_EXIT", 0.9))
    # --- per-stage timeouts (seconds) and request deadline --------------------------------------------------------
    timeout_embed_s: float = field(default_factory=lambda: _f("KA_TIMEOUT_EMBED_S", 2.0))
    timeout_expand_s: float = field(default_factory=lambda: _f("KA_TIMEOUT_EXPAND_S", 5.0))
    timeout_rerank_s: float = field(default_factory=lambda: _f("KA_TIMEOUT_RERANK_S", 8.0))
    timeout_generate_s: float = field(default_factory=lambda: _f("KA_TIMEOUT_GENERATE_S", 10.0))
    enforce_timeouts: str = field(default_factory=lambda: _s("KA_ENFORCE_TIMEOUTS", "auto"))  # auto | true | false
    request_deadline_s: float = field(default_factory=lambda: _f("KA_REQUEST_DEADLINE_S", 30.0))
    # --- retries (SDK level) and circuit breakers -----------------------------------------------------------------
    retry_max: int = field(default_factory=lambda: _i("KA_RETRY_MAX", 1))
    retry_base_delay_s: float = field(default_factory=lambda: _f("KA_RETRY_BASE_DELAY_S", 0.2))
    retry_budget_ratio: float = field(default_factory=lambda: _f("KA_RETRY_BUDGET", 0.10))
    breaker_threshold: int = field(default_factory=lambda: _i("KA_BREAKER_THRESHOLD", 5))
    breaker_cooldown_s: float = field(default_factory=lambda: _f("KA_BREAKER_COOLDOWN_S", 15.0))
    # --- reporting --------------------------------------------------------------------------------------------------
    price_in_per_m: float = field(default_factory=lambda: _f("KA_PRICE_IN_PER_M", 0.30))    # $/1M input tokens
    price_out_per_m: float = field(default_factory=lambda: _f("KA_PRICE_OUT_PER_M", 2.50))  # $/1M output tokens
    log_level: str = field(default_factory=lambda: _s("KA_LOG_LEVEL", "INFO"))

    @property
    def timeouts_enforced(self) -> bool:
        """auto: enforce on network-bound (gemini) stages only; in-process CPU-bound stages gain nothing from a thread hop."""
        v = self.enforce_timeouts.lower()
        return self.backend == "gemini" if v == "auto" else v in ("1", "true", "yes", "on")

    @property
    def origins(self) -> tuple[str, ...]:
        return tuple(o.strip() for o in self.allowed_origins.split(",") if o.strip())
