FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/
COPY data/README.md data/README.md
COPY data/snapshots/ data/snapshots/
COPY evaluation/questions.jsonl evaluation/questions.jsonl
RUN uv sync --frozen --no-dev --no-editable \
    && useradd --system --uid 10001 --create-home appuser \
    && mkdir -p artifacts && chown appuser artifacts
USER appuser
RUN rag-edge index
EXPOSE 8765
CMD ["rag-edge", "serve", "--host", "0.0.0.0"]
