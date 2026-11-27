# Contributing
1. Open an issue first for behaviour changes (retrieval, grading, protocol).
2. Branch `feat/…` or `fix/…`; small PRs; Conventional Commit messages.
3. `python -m pytest -q` and `python scripts/benchmark.py && python scripts/check_regression.py` must pass. If retrieval/grading changed, paste the
   ablation-table diff into the PR (template provided).
4. Every new failure path needs a test that injects the failure (see `tests/test_pipeline_eval.py::FaultTests`).
5. Review checklist lives in `.github/pull_request_template.md`. Reviewers should try to break grounding with a query naming an unknown entity.
6. Releases: update `CHANGELOG.md`, tag `vX.Y.Z` (the tag triggers deploy).
