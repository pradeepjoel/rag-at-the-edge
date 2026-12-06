import pytest

from rag_edge.chunking import build_chunks, chunk_text
from rag_edge.config import RAGConfig


def test_empty_text():
    assert chunk_text("  ", 10, 2) == []


def test_short_text():
    assert chunk_text("one two three", 10, 2) == ["one two three"]


def test_overlap():
    chunks = chunk_text("one two three four five six seven", 4, 1)
    assert chunks[0] == "one two three four"
    assert chunks[1].split()[0] == "four"


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("words here", 4, 4)


def test_source_metadata():
    docs = [{"id": "doc1", "text": "one two three four five", "metadata": {"source": "a.txt"}}]
    result = build_chunks(docs, 3, 1)
    assert result[0]["document_id"] == "doc1"
    assert result[0]["metadata"]["source"] == "a.txt"


def test_config():
    RAGConfig().validate()
    with pytest.raises(ValueError):
        RAGConfig(chunk_size=5, chunk_overlap=5).validate()
