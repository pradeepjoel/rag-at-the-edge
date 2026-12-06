# Retrieval and answer construction

## Passages and representations

Each document keeps a stable source ID. The default word window is 120 with a 30-word overlap. This retains the starter's chunk configuration. The glossary has a median of 23 words per document and a 95th percentile of 84, so most entries fit in one passage. The [executed notebook](../notebooks/rag_experiment.ipynb) compares 48, 120 and 240 words on development questions. All three reached 0.875 keyword Recall@5 in that comparison.

The keyword path uses SQLite FTS5, the Porter tokenizer, an eightfold BM25 title weight and a direct headword lookup. The semantic path embeds the title and passage together with the pinned `all-MiniLM-L6-v2` encoder. Normalized vectors have 384 components. FAISS searches with exact inner product. The query vector is computed once per request. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [FTS5 ranking](https://www.sqlite.org/fts5.html#the_bm25_function) · [FAISS metric definitions](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)

## Ranking and abstention

For hybrid search each channel contributes `1 / (60 + rank)` for each candidate. The candidate pool per channel is the larger of 32 and five times the requested result count. After fusion the service returns at most one passage per document. Keyword, cosine and fused ranking scores use different scales.

A separate evidence score determines whether to answer. Keyword search uses the fraction of significant query terms found in the winning title and passage. Dense search uses the nonnegative cosine score. Hybrid uses their average. The score is a heuristic. The reference thresholds are 0.70, 0.50 and 0.45 for keyword, dense and hybrid. They come from development questions. A glossary-only collection also declines explicit time-specific requests such as a question containing “tomorrow” or “right now.”

## Answering

Source extraction returns up to two original spans from the winning passage. A direct glossary headword lookup prefers its leading definition. Other questions use query-term coverage to select sentences. Every quote carries a document ID and chunk ID. A complete answer also includes the title.

Optional local synthesis gives Ollama up to four sentence spans from each of the top five passages. Each generated claim selects an evidence ID from that request. The application verifies membership, associates the exact stored span, checks basic word overlap and removes repeated claims. Unsupported questions can be declined by either the retrieval gate or the model. A failed model call or invalid response returns the source extract with a visible status. Checking a citation verifies provenance. Assessing full semantic entailment requires reviewing the claim and excerpt together. [Generation replay](../experiments/results/local-generation.json)
