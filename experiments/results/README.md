# Recorded experiments

## Resource measurements

Both runs used an Apple M1 Max with 32 GiB of RAM, Python 3.11.14 and SQLite 3.54.1. Each built the bundled 3,173-document corpus from scratch. A fresh query process then loaded each catalog, answered one cold question and ran 30 warm requests rotating through five questions. The semantic model weights were cached before the timed run.

| Measurement | Keyword | Hybrid |
|---|---:|---:|
| Fresh build | 0.10 s | 31.44 s |
| Unchanged refresh | 1.34 ms | 2.36 ms |
| First load and answer | 2.19 ms | 3.68 s |
| Warm p50 / p95 | 0.99 / 1.42 ms | 6.37 / 7.75 ms |
| SQLite catalog | 2.75 MiB | 9.82 MiB |
| Encoder weights | 0 MiB | 86.66 MiB |
| Peak serving process RSS | 28.19 MiB | 448.48 MiB |

Timings cover the Python pipeline. HTTP transfer, browser rendering and optional LLM inference have separate costs. Peak RSS is the operating system's high-water mark for the query process. Model weight size covers the weight file alone. The raw reports also include build-process peak RSS, package versions, source hashes and every warm trial. These are workstation measurements. [Keyword measurements](lexical-resources.json) · [Hybrid measurements](hybrid-resources.json)

## Retrieval and generation

The [held-out retrieval report](glossary-evaluation.json) contains the label hash, development threshold curves, per-query rankings, exact excerpt checks and error slices. The [evaluation guide](../../docs/evaluation.md) defines each denominator.

The [local synthesis replay](local-generation.json) contains three real generated answers using Ollama and one question declined before inference. Each generated statement links to a source span in the same retrieved context. The first request includes loading work. The replay records four individual cases.
