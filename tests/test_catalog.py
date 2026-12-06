import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from rag_edge import catalog
from rag_edge.config import RAGConfig
from rag_edge.data_loader import read_batch
from rag_edge.pipeline import RAGPipeline


def test_glossary_lineage_duplicates_and_html(tmp_path):
    source = tmp_path / "source.json"
    records = [
        {"term": "ABC", "definition": "A<b>B</b>C stands for one thing."},
        {"term": "abc", "definition": "ABC stands for one thing."},
        {"term": "ABC", "definition": "A second meaning."},
        {"term": "", "definition": "bad"},
    ]
    source.write_text(json.dumps({"glossary": records}))
    p = RAGPipeline()
    meta = p.index(source, tmp_path / "idx")
    assert meta["quality"] == dict(
        records_seen=4, documents=1, duplicates=1, merged_definitions=1, rejected=1
    )
    result = p.ask("What is ABC?")
    assert result["sentences"][0]["text"] == "ABC stands for one thing."
    assert result["retrieved_chunks"][0]["metadata"]["additional_records"] == [3]
    assert result["sources"] == ["nws:abc"]
    with closing(catalog.reader(p.directory)) as conn:
        assert tuple(conn.execute("SELECT * FROM rejects").fetchone()) == (
            source.name,
            4,
            "empty title or text",
        )


def test_news_and_jsonl_quarantine(tmp_path):
    path = tmp_path / "news.json"
    article = {
        "headline": "New rain gauge",
        "short_description": "A field station opened.",
        "link": "https://example.org/a",
        "category": "SCIENCE",
        "date": "2022-05-01",
        "authors": "A Writer",
    }
    path.write_text(
        "\n".join(
            [
                json.dumps(article),
                "{broken",
                "null",
                json.dumps(article),
                json.dumps({**article, "headline": "Conflicting headline"}),
            ]
        )
    )
    batch = read_batch(path)
    assert batch.quality == dict(
        records_seen=5, documents=1, duplicates=1, merged_definitions=0, rejected=3
    )
    assert [r["record"] for r in batch.rejects] == [2, 3, 5]
    doc = next(iter(batch.documents.values()))
    assert doc["id"].startswith("news:") and doc["metadata"]["authors"] == "A Writer"
    assert read_batch(path, 1).seen == 1
    with pytest.raises(ValueError):
        read_batch(path, 0)


def test_refresh_is_atomic_and_unchanged_input_skips_parsing(tmp_path, monkeypatch):
    docs, index = tmp_path / "docs", tmp_path / "index"
    docs.mkdir()
    (docs / "old.txt").write_text("Virga evaporates before reaching the ground.")
    p = RAGPipeline()
    original = p.index(docs, index)
    with monkeypatch.context() as patch:
        patch.setattr(catalog, "read_batch", lambda *a, **k: pytest.fail("unchanged build parsed records"))
        assert p.index(docs, index)["status"] == "unchanged"
    (docs / "old.txt").unlink()
    (docs / "new.txt").write_text("An anemometer measures wind speed.")
    with monkeypatch.context() as patch:
        patch.setattr(
            catalog, "chunk_text", lambda *a: (_ for _ in ()).throw(RuntimeError("interrupted build"))
        )
        with pytest.raises(RuntimeError, match="interrupted"):
            p.index(docs, index)
    assert p.describe()["build_id"] == original["build_id"]
    assert p.ask("virga")["sources"] == ["old.txt"]
    p.index(docs, index)
    assert p.ask("virga")["abstained"]
    assert p.ask("anemometer")["sources"] == ["new.txt"]


def test_two_writers_commit_one_generation(tmp_path):
    source = tmp_path / "sensor.md"
    source.write_text("A rain gauge collects precipitation.")
    index = tmp_path / "index"
    first = RAGPipeline()
    with ThreadPoolExecutor(2) as pool:
        initial = list(pool.map(lambda _: RAGPipeline().index(source, index), range(2)))
    assert {r["status"] for r in initial} == {"built", "unchanged"}
    first.load(index)
    source.write_text("A rain gauge collects liquid precipitation.")
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: RAGPipeline().index(source, index), range(2)))
    assert {r["status"] for r in results} == {"built", "unchanged"}
    assert len({r["build_id"] for r in results}) == 1
    assert "liquid" in first.ask("rain gauge")["answer"]


def test_reuse_vectors_after_change_and_prune_deletions(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    calls = []

    class Encoder:
        def encode(self, texts):
            calls.extend(texts)
            return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

    root = tmp_path / "input"
    root.mkdir()
    files = [root / (name + ".txt") for name in ("alpha", "beta", "gamma")]
    for item in files:
        item.write_text(item.stem + " record.")
    engine = RAGPipeline(RAGConfig(mode="hybrid"))
    monkeypatch.setattr(engine, "_embedder", lambda *_: Encoder())
    meta = engine.index(root, tmp_path / "idx")
    assert meta["vectors_encoded"] == len(calls) == 3
    calls.clear()
    files[0].write_text("A revised alpha record.")
    files[1].unlink()
    updated = engine.index(root, tmp_path / "idx")
    assert updated["vectors_reused"] == updated["vectors_encoded"] == len(calls) == 1
    with closing(catalog.reader(engine.directory)) as conn:
        assert conn.execute("SELECT count(*) FROM embeddings").fetchone()[0] == 2
    assert engine.index(root, tmp_path / "idx")["vectors_encoded"] == 0


def test_invalid_snapshot_preserves_existing_file(tmp_path, monkeypatch):
    from io import BytesIO

    from rag_edge import snapshot

    path = tmp_path / "source.json"
    path.write_text("previous snapshot")
    monkeypatch.setattr(snapshot, "urlopen", lambda *args, **kwargs: BytesIO(b"[]"))
    with pytest.raises(ValueError, match="glossary"):
        snapshot.fetch_snapshot(path)
    assert path.read_text() == "previous snapshot"


def test_multiline_glossary_and_damaged_first_news_row(tmp_path):
    source = tmp_path / "source.json"
    source.write_text('{"glossary": [\n{"term":"Virga","definition":"Falling precipitation."}\n]}')
    assert set(read_batch(source).documents) == {"nws:virga"}
    source.write_text('{\n{"headline":"Weather report","short_description":"Rain on Tuesday."}\n')
    batch = read_batch(source)
    assert batch.quality["documents"] == 1
    assert batch.rejects == [{"source": "source.json", "record": 1, "reason": "invalid JSON"}]
