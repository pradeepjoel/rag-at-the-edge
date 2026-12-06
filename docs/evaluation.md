# Evaluation report

## Question set and protocol

The [64 labeled questions](../evaluation/questions.jsonl) cover direct headword lookup, descriptions that omit the target name, unrelated or unsupported requests, and requests that require time-specific weather data. Each split contains eight lookups, 16 descriptions, five unsupported requests and three time-specific requests. The target headwords are disjoint between splits. Each positive label specifies the canonical glossary document and a phrase that expresses the expected evidence.

All three methods searched the same 3,257 passages. On the 32 development questions the evaluator swept evidence thresholds from zero through one in steps of 0.05. It maximized the mean of answerable success and unsupported abstention, with ties going to the higher threshold. The selected thresholds were frozen for serving and used on the 32 held-out questions. Evaluation uses five distinct document results per question and records per-query predictions, candidate excerpts, scores and latency. [Experiment output](../experiments/results/glossary-evaluation.json) · [Serving thresholds](../src/rag_edge/policy.json)

## Held-out results

| Method | Recall@5 | MRR@5 | Correct cited answers / 24 | Unsupported abstentions / 8 | Correct / all answers returned |
|---|---:|---:|---:|---:|---:|
| Keyword | 0.833 | 0.736 | 9 | 8 | 9/11 |
| Dense | 0.875 | 0.744 | 16 | 7 | 16/25 |
| Hybrid | 0.958 | 0.793 | 17 | 8 | 17/20 |

**Recall@5** is the fraction of labeled documents present in the top five, averaged over answerable queries. Each reference question has one canonical target. **MRR@5** averages the reciprocal of the first relevant rank and gives zero when the relevant document is absent.

**Correct cited answer** requires an emitted answer, a cited canonical document, a verbatim source span and the expected evidence phrase in that excerpt. **Unsupported abstention** measures the fraction of negative questions the system declined. Every emitted extractive answer in this run resolved to its cited passage. That provenance check and the answer-correctness score measure different properties.

## Error analysis

Hybrid retrieval found the canonical source for all eight direct lookups and 15 of 16 description questions. It returned the expected cited evidence for seven direct lookups and ten descriptions. The remaining seven positive cases split into four abstentions and three incorrect answers. [Per-question output](../experiments/results/glossary-evaluation.json)

- The relative-humidity question returned the broader **Humidity** entry. Its text mentions the target, but omits the labeled ratio.
- A question about pellets that bounce returned **Ice Pellets**. The target label was **Sleet**. A single canonical label can penalize a defensible alias.
- The two-thermometer humidity question returned **Thermometer** instead of **Psychrometer**. Common vocabulary favored the more general entry.

The set is small and authored for one English reference collection. It supports comparisons within this experiment. Conclusions about other domains, user populations or hardware require measurements on those inputs.

## Local generation replay

Three definition or comparison requests exercised a local `llama3.2:3b` model. A fourth request asked for a current dew point. The retrieval gate declined it before inference. The replay stores generated claims, exact source spans, citation checks and elapsed times. This four-case demonstration measures integration behavior. The table above measures the extractive system. [Local generation replay](../experiments/results/local-generation.json)

## Reproduction

~~~sh
uv run --frozen --extra semantic rag-edge index --mode hybrid
uv run --frozen --extra semantic rag-edge evaluate --dev-only --output artifacts/dev.json
uv run --frozen --extra semantic rag-edge evaluate --output artifacts/test.json
~~~

To evaluate your own corpus, supply `--questions` with JSONL records specifying `id`, `question`, `split`, `kind`, `relevant_ids` and `evidence`. Use an empty ID list and empty evidence string for unsupported questions. Each split needs both classes. Preserve disjoint target documents across splits.
