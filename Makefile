.PHONY: corpus bench faults test serve stdio docker lint
corpus: ; python scripts/build_corpus.py
bench: corpus ; python scripts/benchmark.py && python scripts/fault_injection.py && python scripts/render_results.py
faults: ; python scripts/fault_injection.py
test: ; python -m pytest -q
serve: ; uvicorn kassist.server:app --host 0.0.0.0 --port 8080
stdio: ; python -m kassist.mcp_stdio
docker: ; docker build -t kassist-mcp .
lint: ; ruff check .
