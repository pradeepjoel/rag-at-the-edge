# Architecture

~~~mermaid
flowchart LR
    A["NWS snapshot / text / JSONL"] --> B["Hash and validate"]
    B --> C["Normalize and deduplicate"]
    B --> Q["Quarantined records"]
    C --> D["Documents and overlapping passages"]
    D --> F["SQLite FTS5 / BM25"]
    D --> E["Optional MiniLM embeddings"]
    E --> V["Vector cache → FAISS"]
    F --> R["Ranked evidence"]
    V --> R
    R --> G["Evidence threshold"]
    G --> X["Source extract or abstention"]
    X --> L["Optional local Ollama synthesis"]
    X --> U["CLI / FastAPI / browser"]
    L --> U
~~~

## Build and refresh

`rag-edge index` hashes each selected file. The build identifier covers the source names and hashes, pipeline version, chunk parameters, optional model revision, mode and input limit. Identical inputs skip parsing and encoding. A changed input triggers a fresh document and passage build. Dense encodings are keyed by encoder identity, revision and passage content, so additions and edits reuse surviving vectors. Removals disappear from search and unused vectors are pruned.

SQLite commits documents, chunks, FTS postings, vectors, rejects and the manifest in one writer transaction. WAL allows query processes to continue reading the previous commit. A failed parse or encoding batch rolls back. Each query takes a consistent read transaction. A running service detects a new build identifier and recreates its in-memory FAISS index on the next semantic query.

## Data layout

| Table | Grain | Fields used by readers |
|---|---|---|
| `documents` | One canonical source document | ID, title, normalized text, source metadata |
| `chunks` | One passage per document and ordinal | Integer ID, document ID, ordinal, passage, optional vector key |
| `search` | FTS5 external-content postings | Title and passage indexed by chunk ID |
| `embeddings` | One unique encoder input | Content key and normalized float32 vector |
| `rejects` | One rejected source record | Source, record position and rejection reason |
| `state` | Current committed build | Input hashes, model identity, settings, counts, quality, profile and timing |

The semantic path reconstructs an exact FAISS inner-product index from the catalog on first use and retains it across requests. The base path loads SQLite only for search. The starter's serialized FAISS indexes with `metadata.json` and `chunks.json` can still be opened with the semantic dependencies. [SQLite FTS5](https://www.sqlite.org/fts5.html) · [FAISS metrics](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)

## Serving contract

`POST /api/ask` accepts `question`, `top_k`, `mode` and `answer_style`. A response carries the build ID, ranking, evidence threshold, cited source excerpts, generation status and elapsed time. `GET /api/index` exposes the active catalog and available features. `GET /health` checks the loaded build. The local [API reference](http://127.0.0.1:8765/docs) includes a runnable request.

The reference deployment binds to loopback. A process keeps one CPU encoder and serializes retrieval on it. LLM requests run after retrieval and use the Ollama chat endpoint on loopback. The web client makes same-origin requests and loads its styles and scripts from the package.
