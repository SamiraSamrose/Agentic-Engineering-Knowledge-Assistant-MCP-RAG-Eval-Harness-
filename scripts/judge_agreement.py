#!/usr/bin/env python
"""(Requires GCP credentials.) Agreement between the deterministic RuleJudge and the Gemini LLMJudge on a test subset:
raw agreement + Cohen's kappa. Run before trusting LLM-judged scores on a new corpus."""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("KA_BACKEND", "gemini")
from kassist.app import build_assistant
from kassist.config import Settings
from kassist.evals.dataset import load_eval
from kassist.evals.judge import LLMJudge, RuleJudge, cohen_kappa
from kassist.factory import components

s = Settings()
asst = build_assistant(s)
_, _, llm = components(s)
rule, judge = RuleJudge(), LLMJudge(llm)
qa = load_eval("data/eval", "test")[:200]
a, b = [], []
by_id = {c.chunk_id: c for c in asst.kb.chunks}
for q in qa:
    r = asst.pipeline.ask(q["question"], use_cache=False)
    cited = by_id[r.citations[0]["chunk_id"]].text if r.citations else ""
    a.append(rule.judge(q, r)["success"]); b.append(judge.judge(q, r, cited)["success"])
print(json.dumps({"n": len(qa), "agreement": sum(x == y for x, y in zip(a, b)) / len(a), "kappa": cohen_kappa(a, b)}))
