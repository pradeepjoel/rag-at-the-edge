import json
from urllib.error import URLError

import pytest

from rag_edge import synthesis
from rag_edge.pipeline import RAGPipeline


@pytest.fixture
def engine(tmp_path):
    source = tmp_path / "rain.txt"
    source.write_text("A rain gauge measures rainfall.")
    rag = RAGPipeline()
    rag.index(source, tmp_path / "index")
    return rag


def test_generated_claim_keeps_real_source_and_quote(engine, monkeypatch):
    reply = {"claims": [{"evidence": "1.1", "text": "The gauge measures rainfall."}]}
    monkeypatch.setattr(synthesis, "_chat", lambda *_: json.dumps(reply))
    answer = engine.ask("rain gauge", llm_model="test")
    assert answer["generation_status"] == "generated"
    assert answer["sentences"][0]["text"] in answer["retrieved_chunks"][0]["text"]
    assert answer["sources"] == ["rain.txt"] and answer["answer"].endswith("[1]")


@pytest.mark.parametrize(
    "reply",
    [
        "bad JSON",
        '{"claims":[{"evidence":"9.1","text":"x"}]}',
        '{"claims":[{"evidence":"1.1","text":"    "}]}',
    ],
)
def test_invalid_model_output_returns_labeled_extract(engine, monkeypatch, reply):
    monkeypatch.setattr(synthesis, "_chat", lambda *_: reply)
    result = engine.ask("rain gauge", llm_model="test")
    assert result["generation_status"] == "fallback_invalid_evidence"
    assert result["sources"] == ["rain.txt"] and "measures rainfall" in result["answer"]


def test_generation_outage_and_abstention(engine, monkeypatch):
    def offline(*args):
        raise URLError("unavailable")

    monkeypatch.setattr(synthesis, "_chat", offline)
    assert engine.ask("rain gauge", llm_model="test")["generation_status"] == "fallback_model_unavailable"
    monkeypatch.setattr(synthesis, "_chat", lambda *_: '{"claims":[]}')
    assert engine.ask("rain gauge", llm_model="test")["reason"] == "model_abstained"
    monkeypatch.setattr(synthesis, "_chat", lambda *_: pytest.fail("unnecessary model request"))
    assert engine.ask("xqzx", llm_model="test")["generation_status"] == "skipped_insufficient_evidence"
