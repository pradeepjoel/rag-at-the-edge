# Evaluation Plan

## Implemented measurements
- Indexing time: load, chunk, embed and index duration.
- Query latency: query embedding, vector retrieval and sentence ranking duration.
- Chunk count.
- Saved FAISS index file size (not total application storage or peak RAM).

## Retrieval and answer quality
Prepare labelled questions and relevant source documents. Evaluate Recall@k, MRR, answer support/faithfulness and answer coverage. The included benchmark does not calculate these metrics because no ground-truth labels are supplied.

## Edge-device measurements
On the target device, measure peak RAM, model disk footprint, cold/warm latency, CPU utilization and energy where possible. Do not claim edge optimization based only on laptop measurements.
