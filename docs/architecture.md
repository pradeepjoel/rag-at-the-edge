# Architecture

```text
Local text files / News JSONL
          |
      Data Loader
          |
  Text Normalization
          |
  Overlapping Chunker
          |
 SentenceTransformer
          |
     FAISS Index
          |
Question -> Query Embedding -> Top-k Retrieval
                                |
                         Retrieved Chunks
                                |
                     Extractive Sentence Ranker
                                |
                       Answer + Source Metadata
```

- **Loader:** reads `.txt`, `.md`, `.jsonl`, and JSON Lines `.json`.
- **Preprocessor/chunker:** normalizes whitespace and creates word-window chunks with overlap.
- **Embedder:** encodes chunks and questions using `all-MiniLM-L6-v2`.
- **Vector store:** FAISS `IndexFlatIP`; normalized vectors make inner product equivalent to cosine similarity.
- **Retriever:** returns highest-scoring chunks.
- **Generator:** ranks source sentences by semantic similarity and returns selected original sentences.
- **Persistence:** `index.faiss`, `chunks.json`, and `metadata.json` are saved locally.
