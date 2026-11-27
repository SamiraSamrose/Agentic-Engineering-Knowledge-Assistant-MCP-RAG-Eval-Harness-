"""Component factory: offline (default) or Gemini-on-Vertex. The single place that knows about GCP."""
from __future__ import annotations

from .config import Settings
from .embeddings import HashingEmbedder
from .resilience import RetryBudget


def components(s: Settings):
    """Return (embedder, pipeline_kwargs, llm_or_None) for the configured backend.

    gemini backend needs: GOOGLE_CLOUD_PROJECT, application-default credentials (or a service account on Cloud Run),
    and the Vertex AI API enabled.
    """
    if s.backend != "gemini":
        return HashingEmbedder(1024), {}, None
    from .embeddings import VertexEmbedder
    from .expand import LLMExpander
    from .generate import GeminiGenerator
    from .llm import GeminiClient
    from .rerank import LLMReranker
    if not s.gcp_project:
        raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set for KA_BACKEND=gemini")
    budget = RetryBudget(s.retry_budget_ratio)  # one budget shared by every Vertex call in the process
    llm = GeminiClient(s.gcp_project, s.gcp_location, s.gemini_model, timeout_s=s.timeout_generate_s,
                       max_retries=s.retry_max, base_delay_s=s.retry_base_delay_s, budget=budget)
    embedder = VertexEmbedder(s.gcp_project, s.gcp_location, s.embed_model, timeout_s=s.timeout_embed_s,
                              max_retries=s.retry_max, base_delay_s=s.retry_base_delay_s, budget=budget)
    return embedder, dict(expander=LLMExpander(llm), reranker=LLMReranker(llm), generator=GeminiGenerator(llm)), llm
