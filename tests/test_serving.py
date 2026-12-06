import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest

from rag_edge.api import create_app
from rag_edge.config import RAGConfig
from rag_edge.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_question_citation_and_http_errors(tmp_path):
    p = RAGPipeline()
    p.index(ROOT / "data/sample_documents", tmp_path)

    async def verify():
        transport = httpx.ASGITransport(app=create_app(tmp_path))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/health")).json()["status"] == "ready"
            assert (await client.get("/api/index")).json()["modes"] == ["lexical"]
            assert (
                (await client.get("/")).status_code
                == (await client.get("/assets/app.js")).status_code
                == 200
            )
            result = (await client.post("/api/ask", json={"question": "What is FAISS?"})).json()
            assert result["sources"] == ["faiss.txt"]
            assert result["sentences"][0]["text"] in result["retrieved_chunks"][0]["text"]
            for body in (
                {"question": " "},
                {"question": "x", "top_k": 0},
                {"question": "abc", "mode": "hybrid"},
            ):
                assert (await client.post("/api/ask", json=body)).status_code == 422
            assert (await client.post("/api/ask", json={"question": "xyzyxabcdefgh?"})).json()["abstained"]

    asyncio.run(verify())


def test_uppercase_headword_that_is_a_stop_word(tmp_path):
    source = tmp_path / "nws.json"
    source.write_text(json.dumps({"glossary": [{"term": "AS", "definition": "A glossary abbreviation."}]}))
    engine = RAGPipeline()
    engine.index(source, tmp_path / "idx")
    assert engine.ask("What is AS?")["sources"] == ["nws:as"]


def test_date_specific_guard_is_glossary_only(tmp_path):
    source = tmp_path / "nws.json"
    source.write_text(
        json.dumps(
            {"glossary": [{"term": "Dew Point", "definition": "A measure of atmospheric moisture."}]}
        )
    )
    p = RAGPipeline()
    p.index(source, tmp_path / "idx")
    result = p.ask("What is the dew point today?")
    assert result["reason"] == "requires_time_specific_data" and result["sources"] == []
    source = tmp_path / "daily.txt"
    source.write_text("The dew point today is in the morning bulletin.")
    p.index(source, tmp_path / "idx")
    assert p.ask("What is the dew point today?")["reason"] == "supported"


@pytest.mark.skipif(
    os.environ.get("RAG_EDGE_RUN_MODEL") != "1",
    reason="requires the cached MiniLM model and semantic extra",
)
def test_real_model_and_original_faiss_format(tmp_path):
    import numpy as np

    from rag_edge.vector_store import FaissVectorStore

    engine = RAGPipeline(RAGConfig(mode="hybrid"))
    data = ROOT / "data/sample_documents"
    meta = engine.index(data, tmp_path / "new")
    assert meta["vector_dimension"] == 384
    fresh = RAGPipeline()
    fresh.load(tmp_path / "new")
    for mode in ("dense", "hybrid"):
        assert fresh.ask("What is FAISS?", mode=mode)["sources"] == ["faiss.txt"]
    old = tmp_path / "old"
    store = FaissVectorStore()
    store.build(np.ones((1, 384), dtype="float32") / np.sqrt(384))
    store.save(old)
    (old / "metadata.json").write_text(
        json.dumps({"model_name": meta["model_name"], "number_of_chunks": 1})
    )
    (old / "chunks.json").write_text(
        json.dumps(
            [
                {
                    "chunk_id": 0,
                    "chunk_number": 0,
                    "document_id": "doc",
                    "metadata": {},
                    "text": "FAISS searches vectors.",
                }
            ]
        )
    )
    assert fresh.load(old)["legacy"]
    assert fresh.ask("FAISS", threshold=0)["retrieved_chunks"][0]["document_id"] == "doc"
