#!/usr/bin/env python
"""CI gate on results/results.json. Thresholds sit a few points below current measured values so noise passes
but a real regression (e.g. a broken change to grounding/fallback) fails the build."""
import json, sys
R = json.load(open("results/results.json")); F = json.load(open("results/faults.json"))
H = R["headline"]; final = next(s for s in R["ablation"] if s["config"].startswith("R7"))
outage = next(f for f in F if f["p_fail"] == 1.0 and f["pipeline"] == "R7")
checks = {
  "success(R7) >= 0.80": final["success"] >= 0.80,
  "hallucination(R7) == 0": final["hallucination_rate"] == 0.0,
  "failure reduction vs baseline >= 60%": H["failure_reduction_rel"] >= 0.60,
  "paired-bootstrap CI lower bound > +0.30": H["success_gain_ci95"][0] > 0.30,
  "R7 error_rate == 0": final["error_rate"] == 0.0,
  "total-outage success(R7) >= 0.75": outage["success"] >= 0.75,
  "total-outage errors(R7) == 0": outage["error_rate"] == 0.0,
}
for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
sys.exit(0 if all(checks.values()) else 1)
