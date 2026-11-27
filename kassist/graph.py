"""Minimal dependency-free state graph (nodes + conditional edges). Node functions are plain
`fn(state) -> dict` so the SAME nodes can be mounted on LangGraph (see kassist/lg_app.py)."""
from __future__ import annotations

from typing import Callable, Optional

END = "__end__"


class StateGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, Callable[[dict], dict]] = {}
        self.routers: dict[str, Callable[[dict], str]] = {}
        self.entry = ""

    def add_node(self, name: str, fn: Callable[[dict], dict]) -> None:
        self.nodes[name] = fn

    def add_edge(self, src: str, dst: str) -> None:
        self.routers[src] = lambda _s, d=dst: d

    def add_conditional_edges(self, src: str, router: Callable[[dict], str]) -> None:
        self.routers[src] = router

    def set_entry(self, name: str) -> None:
        self.entry = name

    def run(self, state: dict, max_steps: int = 32, pre_hook: Optional[Callable[[dict, str], Optional[str]]] = None) -> dict:
        """Execute from the entry node. `pre_hook(state, node)` may return a different node to run instead
        (used for the request-deadline cut-over to `abstain`)."""
        cur = self.entry
        for _ in range(max_steps):
            if pre_hook is not None:
                cur = pre_hook(state, cur) or cur
            state.setdefault("path", []).append(cur)
            state.update(self.nodes[cur](state) or {})
            cur = self.routers[cur](state)
            if cur == END:
                return state
        raise RuntimeError("graph exceeded max_steps (cycle?)")
