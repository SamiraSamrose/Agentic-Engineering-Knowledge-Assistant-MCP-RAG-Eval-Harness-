#!/usr/bin/env python
"""Generate the synthetic corpus (3,000 docs by default) and the dev/test evaluation sets. Deterministic."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kassist.corpus import generate_corpus, save_docs
from kassist.evals.dataset import build_eval, save_eval

ap = argparse.ArgumentParser()
ap.add_argument("--services", type=int, default=600)
ap.add_argument("--out", default="data/corpus/docs.jsonl")
ap.add_argument("--eval-dir", default="data/eval")
a = ap.parse_args()
docs, fakes = generate_corpus(a.services)
sha = save_docs(docs, a.out)
rows = build_eval(docs, fakes)
save_eval(rows, a.eval_dir)
words = sum(len(d.text.split()) for d in docs)
meta = {"docs": len(docs), "services": a.services, "words": words, "corpus_sha256": sha, "eval_rows": len(rows)}
Path(a.eval_dir, "META.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta))
