# Project walkthrough

Field Index helps someone reading a weather bulletin look up unfamiliar terminology offline. A reproducible source snapshot, an evaluated search policy and a local serving application form one end-to-end project.

## Show the product

Run `make hybrid` and open the [reference desk](http://127.0.0.1:8765). Search for “What is virga?” Read the excerpt and open the publisher's link. Switch between keyword, semantic and hybrid retrieval, then expand the ranked evidence. Ask for the dew point in Lyon right now to see how the glossary handles a request for live measurements.

## Trace the data engineering

Start with the [raw-source receipt](../data/snapshots/provenance.json). Run `rag-edge status` in the project environment and reconcile the raw records, duplicate, merged definitions and published documents. Repeat the same index build and inspect `status` and `vectors_encoded` in its JSON output. A checksum match skips normalization. The [refresh tests](../tests/test_catalog.py) exercise a changed input, a removed document, concurrent writers and an interrupted build.

## Explain a data science decision

Open the [executed notebook](../notebooks/rag_experiment.ipynb). The document-length profile explains why most entries fit in one passage. Compare the three chunk settings and then inspect a question the hybrid retriever answered incorrectly. Use the [held-out report](evaluation.md) to distinguish retrieval rank, evidence correctness and abstention.

## Demonstrate the AI engineering

The semantic index uses one CPU MiniLM encoder for both passages and questions. A live process retains the FAISS index. If a local Ollama model is enabled, ask how sea and land breezes differ. The browser places the original source excerpts under the generated response. Inspect `generation_status` to distinguish a generated reply, a source extract, a fallback and an abstention.

## Discuss the deployment budget

Use the [resource report](../experiments/results/README.md) to compare the memory and latency of the keyword and hybrid paths. The measurements were taken on an Apple M1 Max workstation. On another device, run the same benchmark with its actual operating system, memory and CPU available. The project includes a preindexed keyword Docker image recipe for a compact deployment.
