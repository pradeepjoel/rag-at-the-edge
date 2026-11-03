# Methodology

## Processing
1. Load local text files or JSON Lines news records.
2. Normalize whitespace and skip empty records.
3. Split into word windows (default 120 words, 30-word overlap).
4. Encode with `sentence-transformers/all-MiniLM-L6-v2`.
5. L2-normalize embeddings and index with FAISS `IndexFlatIP`.
6. Embed the query, retrieve top-k chunks, split them into sentences, and rank sentences by query similarity.
7. Return the selected source sentences and source identifiers.

## Defaults
- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Chunk size: 120 words
- Overlap: 30 words
- Top-k: 4
- Answer length: 3 sentences

## Reproducibility
Record hardware, OS, Python and library versions, model identifier, dataset revision and size, chunk parameters, top-k, query set, indexing time, query latency and index size. Repeat timing trials and report mean/spread.

## References to verify for final academic citation
- Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” NeurIPS 2020.
- Reimers and Gurevych, “Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,” EMNLP-IJCNLP 2019.
- Johnson, Douze, and Jégou, “Billion-scale similarity search with GPUs,” IEEE Transactions on Big Data, 2019.
- The exact News Category Dataset v3 release and its licence.
Verify publication metadata and your institution's IEEE citation requirements before submission.
