"""Tiny dependency-free Prometheus text-format metrics (counter + histogram)."""
from __future__ import annotations

import threading
from collections import defaultdict

LATENCY_BUCKETS_MS = (50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000)


class Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[tuple[str, tuple], float] = defaultdict(float)
        self.hist: dict[tuple[str, tuple], list[float]] = {}
        self.help: dict[str, str] = {}

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        with self._lock:
            self.counters[(name, tuple(sorted(labels.items())))] += value

    def observe(self, name: str, value: float, **labels) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            h = self.hist.setdefault(key, [0.0] * (len(LATENCY_BUCKETS_MS) + 2))  # buckets..., sum, count
            for i, b in enumerate(LATENCY_BUCKETS_MS):
                if value <= b:
                    h[i] += 1
            h[-2] += value
            h[-1] += 1

    @staticmethod
    def _lbl(labels: tuple, extra: str = "") -> str:
        parts = [f'{k}="{v}"' for k, v in labels] + ([extra] if extra else [])
        return "{" + ",".join(parts) + "}" if parts else ""

    def render(self) -> str:
        out: list[str] = []
        with self._lock:
            for (name, labels), v in sorted(self.counters.items()):
                out.append(f"{name}{self._lbl(labels)} {v}")
            for (name, labels), h in sorted(self.hist.items()):
                for i, b in enumerate(LATENCY_BUCKETS_MS):
                    le = 'le="%s"' % b
                    out.append(f"{name}_bucket{self._lbl(labels, le)} {h[i]}")
                inf = 'le="+Inf"'
                out.append(f"{name}_bucket{self._lbl(labels, inf)} {h[-1]}")
                out.append(f"{name}_sum{self._lbl(labels)} {h[-2]}")
                out.append(f"{name}_count{self._lbl(labels)} {h[-1]}")
        return "\n".join(out) + "\n"


METRICS = Registry()
