UV ?= uv
PORT ?= 8765

.PHONY: demo hybrid evaluate test

demo:
	$(UV) run --frozen rag-edge index --mode lexical --index-dir artifacts/portable
	$(UV) run --frozen rag-edge serve --index-dir artifacts/portable --port $(PORT)

hybrid:
	$(UV) run --frozen --extra semantic rag-edge index --mode hybrid
	$(UV) run --frozen --extra semantic rag-edge serve --port $(PORT)

evaluate:
	$(UV) run --frozen --extra semantic rag-edge index --mode hybrid
	$(UV) run --frozen --extra semantic rag-edge evaluate

test:
	$(UV) run --frozen ruff check .
	$(UV) run --frozen pytest -q
