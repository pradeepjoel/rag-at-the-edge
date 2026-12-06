"""The catalog, search rows and embedding cache share one SQLite commit."""

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from time import perf_counter, sleep

from .chunking import chunk_text
from .data_loader import read_batch, source_snapshot

DATABASE = "catalog.sqlite3"
SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL, metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
    chunk_number INTEGER NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL, embedding_key TEXT,
    UNIQUE (document_id, chunk_number)
);
CREATE INDEX IF NOT EXISTS chunk_embeddings ON chunks(embedding_key);
CREATE INDEX IF NOT EXISTS chunk_titles ON chunks(title COLLATE NOCASE, chunk_number);
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(
    title, text, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS rejects (source TEXT NOT NULL, record INTEGER NOT NULL, reason TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), manifest TEXT NOT NULL);
"""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def reader(directory):
    path = (Path(directory) / DATABASE).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No catalog at {path}. Run rag-edge index first.")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("BEGIN")
    return conn


def manifest(conn):
    row = conn.execute("SELECT manifest FROM state WHERE id=1").fetchone()
    if not row:
        raise ValueError("The catalog has no completed build")
    result = json.loads(row[0])
    if result["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported catalog version. Build a new index directory.")
    return result


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, ceil(len(ordered) * fraction) - 1)] if ordered else None


def _fill_vectors(conn, pending, encoder_factory):
    if not pending:
        return
    encoder = encoder_factory()
    import numpy as np

    items = list(pending.items())
    for start in range(0, len(items), 32):
        batch = items[start : start + 32]
        vectors = np.asarray(encoder.encode([text for _, text in batch]), dtype="<f4")
        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(batch)
            or not vectors.shape[1]
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Encoder returned an invalid embedding batch")
        conn.executemany(
            "INSERT INTO embeddings VALUES (?, ?)",
            [(key, vector.tobytes()) for (key, _), vector in zip(batch, vectors, strict=True)],
        )


def _enable_wal(conn):
    # The first switch from rollback journal to WAL can report SQLITE_BUSY immediately
    # when two processes initialize the same file, even with a connection busy timeout.
    deadline = perf_counter() + 120
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
            return
        except sqlite3.OperationalError as error:
            if (
                error.sqlite_errorcode & 255 not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                or perf_counter() >= deadline
            ):
                raise
            sleep(0.025)


def build(source, directory, config, max_documents, encoder_factory):
    started = perf_counter()
    files = source_snapshot(source)
    inputs = {item.name: item.sha256 for item in files}
    dense = config.mode != "lexical"
    settings = {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": 2,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "default_mode": config.mode,
        "model_name": config.model_name if dense else None,
        "model_revision": config.revision if dense else None,
        "max_documents": max_documents,
    }
    build_id = digest([settings, inputs])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / DATABASE, timeout=120)) as conn:
        _enable_wal(conn)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM state WHERE id=1").fetchone():
                old = manifest(conn)
                if old["build_id"] == build_id:
                    return {
                        **old,
                        "status": "unchanged",
                        "vectors_encoded": 0,
                        "vectors_reused": old["unique_vectors"],
                        "elapsed_seconds": perf_counter() - started,
                    }
            batch = read_batch(source, max_documents, files=files)
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM rejects")
            cached = {r[0] for r in conn.execute("SELECT key FROM embeddings")} if dense else set()
            pending = {}
            used = set()
            words = []
            n_chunks = 0
            multi = 0
            for doc_id, doc in sorted(batch.documents.items()):
                title, body = doc["title"], doc["text"]
                conn.execute(
                    "INSERT INTO documents VALUES (?, ?, ?, ?)",
                    (doc_id, title, body, json.dumps(doc["metadata"], ensure_ascii=False)),
                )
                chunks = chunk_text(body, config.chunk_size, config.chunk_overlap)
                words.append(len(body.split()))
                multi += len(chunks) > 1
                for n, text in enumerate(chunks):
                    key = None
                    if dense:
                        passage = f"{title}. {text}"
                        key = digest([config.model_name, config.revision, passage])
                        used.add(key)
                        if key not in cached:
                            pending[key] = passage
                    conn.execute(
                        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                        (n_chunks, doc_id, n, title, text, key),
                    )
                    n_chunks += 1
            _fill_vectors(conn, pending, encoder_factory)
            conn.execute(
                "DELETE FROM embeddings WHERE NOT EXISTS "
                "(SELECT 1 FROM chunks WHERE chunks.embedding_key=embeddings.key)"
            )
            dimensions = conn.execute("SELECT DISTINCT length(vector) / 4 FROM embeddings").fetchall()
            if len(dimensions) > 1:
                raise ValueError("Inconsistent vector dimensions")
            conn.execute("INSERT INTO search(search) VALUES('rebuild')")
            conn.executemany("INSERT INTO rejects VALUES (:source, :record, :reason)", batch.rejects)
            result = {
                **settings,
                "build_id": build_id,
                "built_at": datetime.now(timezone.utc).isoformat(),
                "inputs": batch.inputs,
                "quality": batch.quality,
                "kinds": dict(Counter(d["metadata"]["kind"] for d in batch.documents.values())),
                "number_of_chunks": n_chunks,
                "number_of_documents": len(words),
                "vector_dimension": dimensions[0][0] if dense else 0,
                "unique_vectors": len(used),
                "vectors_encoded": len(pending),
                "vectors_reused": len(used & cached),
                "profile": {
                    "document_words_p50": percentile(words, 0.5),
                    "document_words_p95": percentile(words, 0.95),
                    "document_words_max": max(words),
                    "multi_chunk_documents": multi,
                    "word_histogram": [
                        {"label": label, "count": sum(low <= w < high for w in words)}
                        for label, low, high in (
                            ("1–10", 1, 11),
                            ("11–25", 11, 26),
                            ("26–50", 26, 51),
                            ("51–100", 51, 101),
                            ("101+", 101, float("inf")),
                        )
                    ],
                },
                "build_seconds": perf_counter() - started,
            }
            conn.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (json.dumps(result),))
    return {**result, "status": "built", "elapsed_seconds": perf_counter() - started}


def vector_store(conn):
    import numpy as np

    from .vector_store import FaissVectorStore

    rows = conn.execute(
        "SELECT e.vector FROM chunks c JOIN embeddings e ON c.embedding_key=e.key ORDER BY c.id"
    )
    vectors = np.stack([np.frombuffer(row[0], dtype="<f4") for row in rows])
    store = FaissVectorStore()
    store.build(vectors)
    return store
