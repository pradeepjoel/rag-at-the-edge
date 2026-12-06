from contextlib import closing
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import __version__, catalog
from .pipeline import RAGPipeline

ASSETS = Path(__file__).with_name("web")


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["lexical", "dense", "hybrid"] | None = None
    answer_style: Literal["extractive", "synthesis"] = "extractive"
    top_k: int = Field(default=4, ge=1, le=25)


def create_app(index_dir, llm_model=None):
    engine = RAGPipeline()
    engine.load(index_dir)
    app = FastAPI(title="RAG at the Edge", version=__version__, docs_url=None, redoc_url=None)
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(ASSETS / "index.html")

    @app.get("/docs", include_in_schema=False)
    def docs():
        return FileResponse(ASSETS / "api.html")

    @app.get("/health")
    def health():
        meta = engine.describe()
        return {"status": "ready", "build_id": meta.get("build_id", "legacy")}

    @app.get("/api/index")
    def profile():
        meta = engine.describe()
        modes = ["dense"] if meta.get("legacy") else ["lexical"]
        if not meta.get("legacy") and meta["vector_dimension"]:
            modes.extend(["dense", "hybrid"])
        if list(meta.get("kinds", {})) == ["glossary"]:
            examples = [
                "What is a rain shadow?",
                "What is virga?",
                "Which instrument measures atmospheric pressure?",
            ]
        elif meta.get("legacy"):
            examples = ["What is FAISS used for?"]
        else:
            with closing(catalog.reader(index_dir)) as conn:
                examples = [
                    f"What is {r[0]}?"
                    for r in conn.execute("SELECT title FROM documents ORDER BY id LIMIT 3")
                ]
        return {**meta, "modes": modes, "examples": examples, "llm_model": llm_model}

    @app.post("/api/ask")
    def answer(request: Question):
        try:
            if request.answer_style == "synthesis" and not llm_model:
                raise ValueError("Start the server with --llm-model to enable local synthesis")
            return engine.ask(
                request.question,
                request.top_k,
                mode=request.mode,
                llm_model=llm_model if request.answer_style == "synthesis" else None,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (RuntimeError, ImportError) as exc:
            raise HTTPException(503, str(exc)) from exc

    return app
