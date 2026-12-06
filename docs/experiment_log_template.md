# Experiment record

| Record | Value to capture |
|---|---|
| Corpus | Source, acquisition date, file hash, document and passage counts |
| Build | Build identifier, code version, word window, overlap, model name and immutable revision |
| Device | CPU, architecture, RAM, OS, Python and library versions |
| Task | Question-set hash, split, result count and retrieval mode |
| Decision | Development-calibrated evidence threshold and selection rule |
| Quality | Recall@k, MRR@k, answerable success, unsupported abstention and number answered |
| Resources | Cold build, unchanged build, first response, warm p50/p95, peak RSS and disk bytes |
| Interpretation | One representative failure, conditions measured and hypotheses to test next |

The [benchmark](../experiments/benchmark.py) and [evaluator](../src/rag_edge/evaluation.py) emit machine-readable records. Keep the question-level results alongside any reported averages.
