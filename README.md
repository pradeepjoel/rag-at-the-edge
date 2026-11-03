# RAG at the Edge — Lightweight Extractive RAG

A local-first Retrieval-Augmented Generation prototype for studying retrieval quality and resource costs in constrained environments. This version uses extractive answer generation: it selects source sentences rather than generating new prose with an LLM.

## Pipeline
Documents → preprocessing → overlapping chunks → `all-MiniLM-L6-v2` embeddings → FAISS vector search → top-k retrieval → extractive sentence ranking → answer with source references.

## Features
- Load `.txt` and `.md` files from a directory.
- Load News Category Dataset v3 JSON Lines files (download separately; not bundled).
- Sentence Transformers embeddings and local FAISS `IndexFlatIP` index.
- Extractive answer selection with source traceability.
- CLI for indexing and asking questions.
- Basic benchmark and unit tests.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:PYTHONPATH = "src"
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

## Run sample demo
```powershell
python -m rag_edge.cli index --source data/sample_documents --index-dir artifacts/sample
python -m rag_edge.cli ask --index-dir artifacts/sample --question "What is FAISS used for?"
```
The first run downloads the embedding model if it is not cached.

## News dataset
Download News Category Dataset v3 from Kaggle, check its licence/terms, and place the extracted JSON Lines file at `data/news/News_Category_Dataset_v3.json`. Then:
```powershell
python -m rag_edge.cli index --source data/news/News_Category_Dataset_v3.json --index-dir artifacts/news --max-documents 1000
python -m rag_edge.cli ask --index-dir artifacts/news --question "What stories discuss climate change?"
```
The dataset is not included in this repository and `data/news/` is git-ignored. The loader uses fields such as `headline`, `short_description`, `category`, `authors`, `date`, and `link`.

## Benchmark and tests
```powershell
python experiments/benchmark.py --source data/sample_documents --output experiments/results/sample.json
pip install -r requirements-dev.txt
pytest -q
```
Benchmark results are measured on the machine running the script; no results are fabricated. Record hardware, RAM, OS, Python version, dataset size, chunk parameters and model version when reporting results.

## Important limitations
- The prototype is CPU-capable but has not been validated on a specific edge device.
- The benchmark reports query latency, indexing time, chunk count and FAISS index-file size; index-file size is not total model footprint or peak RAM.
- Extractive answers are traceable but may be less fluent and cannot synthesize beyond retrieved sentences.
- Model download requires internet on first use; inference and document processing are local once cached.

See `docs/` for project overview, architecture, methodology and evaluation.
