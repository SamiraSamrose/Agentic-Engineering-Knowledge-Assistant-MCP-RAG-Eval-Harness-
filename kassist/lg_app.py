"""Mount the SAME pipeline nodes on LangGraph (requires `pip install langgraph`).

Invoke with the same initial state as the native engine:
    graph = build_langgraph(pipe)
    out = graph.invoke({"question": q, "ctx": RunContext(q), "deadline": time.monotonic() + pipe.cfg.deadline_s})
The request-deadline cut-over is applied per node, matching `Pipeline.deadline_hook` on the native engine.
"""
from __future__ import annotations

import time

from .graph import END
from .metrics import METRICS
from .pipeline import Pipeline


def build_langgraph(pipe: Pipeline):
    from langgraph.graph import END as LG_END, StateGraph

    def with_deadline(name: str, fn):
        def run(state: dict) -> dict:
            if name not in ("answer", "abstain") and time.monotonic() >= state.get("deadline", float("inf")):
                METRICS.inc("ka_deadline_exceeded_total")
                return {"route": "abstain", "reason": "deadline_exceeded", "answer": "", "abstained": True, "citations": []}
            return fn(state)
        return run

    g = StateGraph(dict)
    for name in Pipeline.EDGES:
        g.add_node(name, with_deadline(name, getattr(pipe, f"n_{name}")))
    g.set_entry_point("analyze")
    for name, targets in Pipeline.EDGES.items():
        mapping = {t: (LG_END if t == END else t) for t in targets}
        # a deadline cut-over may route any node to "abstain", so every conditional edge must allow it
        mapping.setdefault("abstain", "abstain")
        g.add_conditional_edges(name, lambda st: st["route"], mapping)
    return g.compile()
