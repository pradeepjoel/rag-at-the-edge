# RAG at the Edge

An offline reference desk for weather terminology. Ask “What is virga?” and inspect the National Weather Service definition, the passage used to answer, and the other entries the search considered. A bundled snapshot makes the whole path from raw data to a working application reproducible. [NWS data API](https://www.weather.gov/documentation/services-web-api)

![Field Index showing a cited answer from the weather glossary and the distribution of document lengths](docs/images/reference-desk.png)

## Try the project with Docker

Download and extract the source ZIP, or clone the repository. Open a terminal in the folder containing `compose.yaml` and run the following command with Docker running.

~~~sh
docker compose up --build -d
~~~

Open [Field Index](http://127.0.0.1:8765) on the same computer. Ask **What is virga?**, open the cited definition and expand the retrieved passages. The Docker demo includes keyword search over 3,173 glossary entries, the browser interface and the [local API reference](http://127.0.0.1:8765/docs). The first build downloads the dependencies and indexes the bundled snapshot. Subsequent searches run offline.

To stop the demo, run `docker compose down` from the same folder. If another application uses port 8765, set `FIELD_INDEX_PORT=8766` in a file named `.env` next to `compose.yaml` and open [port 8766](http://127.0.0.1:8766) after starting the demo.

## Run with Python

From the project directory, with Python 3.11 or 3.12 and `uv` installed, start the demo.

~~~sh
make demo
~~~

Open [Field Index](http://127.0.0.1:8765). This command installs the locked base environment, indexes the bundled corpus, and starts the keyword application. Once the dependencies are installed, the demo runs offline. The initial page shows a real query result. Expand a retrieved entry to inspect its text and score.

The same commands work directly in PowerShell, macOS Terminal, or a Linux shell.

~~~sh
uv run --frozen rag-edge index --index-dir artifacts/portable
uv run --frozen rag-edge serve --index-dir artifacts/portable
~~~

For semantic and hybrid search, run `make hybrid`. The first build downloads the pinned MiniLM model. The alternative below runs a single cited query and exits.

~~~sh
uv run --frozen --extra semantic rag-edge index --mode hybrid
uv run --frozen --extra semantic rag-edge ask --question "Which instrument measures atmospheric pressure?"
~~~

## What this project demonstrates

| Role | Working implementation | Evidence to inspect |
|---|---|---|
| Data engineer | Acquire a source snapshot, check its hash, normalize HTML, merge repeated headwords, quarantine rejected rows and publish a transactional SQLite catalog. Reuse unchanged embeddings on refresh. | [Data contract](data/README.md) and [catalog builder](src/rag_edge/catalog.py) |
| Data scientist | Profile document length, vary chunk size, compare three retrievers, calibrate abstention on development labels and inspect held-out errors. | [Executed experiment notebook](notebooks/rag_experiment.ipynb) and [evaluation report](docs/evaluation.md) |
| AI engineer | Serve CPU MiniLM and FAISS alongside BM25, combine their rankings, return source-linked evidence, and optionally generate a multi-source answer with a local LLM. | [Serving architecture](docs/architecture.md) and [generation replay](experiments/results/local-generation.json) |

## What the experiment found

The snapshot contained **3,183 records**. One exact duplicate and nine additional definitions for existing headwords yielded **3,173 documents** and **3,257 passages**. The project includes 64 manually authored questions. Each split contains 24 answerable questions and eight unsupported questions. The two splits use disjoint target headwords.

| Held-out method | Labeled source in top 5 | MRR@5 | Correct cited answer | Unsupported questions declined |
|---|---:|---:|---:|---:|
| BM25 keyword search | 20/24 | 0.736 | 9/24 | 8/8 |
| MiniLM + FAISS | 21/24 | 0.744 | 16/24 | 7/8 |
| Hybrid rank fusion | **23/24** | **0.793** | **17/24** | **8/8** |

The answer score requires the labeled source and evidence phrase in a verbatim excerpt. For example, hybrid search answered a question about relative humidity with the broader humidity entry. The evaluation counts that as a miss. These figures describe the extractive answer path and this fixed English glossary. [Per-question predictions, labels and thresholds](experiments/results/glossary-evaluation.json)

## Generate a local synthesis

With Ollama running locally and the model available, the generator can combine evidence from more than one passage. Each claim selects a source span by ID. The application resolves that ID to the original text and returns the citation. An invalid reply or unavailable model produces a labeled extractive fallback. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

~~~sh
ollama pull llama3.2:3b
uv run --frozen --extra semantic rag-edge ask --llm-model llama3.2:3b --question "How do a sea breeze and a land breeze differ?"
uv run --frozen --extra semantic rag-edge serve --llm-model llama3.2:3b
~~~

In the browser, select **Local synthesis** under **Answer style**. The default **Source extract** uses the calibrated evidence gate and quotes the winning passage. The glossary supplies definitions. Questions about current conditions require a separate observations or forecast source.

## Reproduce the results

~~~sh
make test
make evaluate
uv run --frozen --extra notebook jupyter-execute --inplace notebooks/rag_experiment.ipynb
uv run --frozen python experiments/benchmark.py --mode lexical --output artifacts/lexical-resources.json
uv run --frozen --extra semantic python experiments/benchmark.py --mode hybrid --output artifacts/hybrid-resources.json
uv run --frozen --extra semantic python experiments/check_generation.py --model llama3.2:3b
~~~

`make evaluate` writes a new report to `artifacts/evaluation.json`. The benchmark builds in a temporary directory, starts a fresh query process and records cold latency, warm p50/p95, catalog size, encoder weights and peak process memory. [Recorded resource measurements](experiments/results/README.md)

## Index another collection

~~~sh
uv run --frozen rag-edge index --source data/sample_documents --index-dir artifacts/sample
uv run --frozen rag-edge ask --index-dir artifacts/sample --question "What is FAISS used for?"
uv run --frozen rag-edge status --index-dir artifacts/sample
~~~

Local text, Markdown, generic JSON Lines, and News Category JSON Lines are supported. `rag-edge fetch` downloads a fresh NWS snapshot to `data/raw/nws-glossary.json`. Pass that path to `index --source` to refresh a catalog. File and record contracts are in the [data guide](data/README.md).

## Run with the Docker CLI

From the project directory, Docker Engine can also build and run the image directly.

~~~sh
docker build -t rag-at-the-edge:local .
docker run --rm -p 127.0.0.1:8765:8765 rag-at-the-edge:local
~~~

The image contains a prebuilt keyword catalog and serves as an unprivileged user. The browser, API reference and search assets are local. See the [API reference](http://127.0.0.1:8765/docs) on a running instance.

For a short presentation of the work, use the [project walkthrough](docs/project_overview.md). Implementation details are in the [architecture](docs/architecture.md) and [methodology](docs/methodology.md).
