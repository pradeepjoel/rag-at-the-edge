import json
from contextlib import closing
from pathlib import Path
from threading import RLock
from time import perf_counter

from . import catalog
from .config import MODES, RAGConfig
from .embeddings import SentenceEmbedder
from .generation import extract
from .retrieval import Retriever, search

POLICY = json.loads(Path(__file__).with_name("policy.json").read_text("utf-8"))


class RAGPipeline:
    def __init__(self, config=None):
        self.config = config or RAGConfig()
        self.config.validate()
        self.directory = None
        self._encoder = self._encoder_id = self._store = self._store_id = self._legacy = None
        self._lock = RLock()

    def _embedder(self, name, revision):
        key = name, revision
        if key != self._encoder_id:
            self._encoder = SentenceEmbedder(name, revision)
            self._encoder_id = key
        return self._encoder

    def index(self, source, index_dir, max_documents=None):
        with self._lock:
            meta = catalog.build(
                source,
                index_dir,
                self.config,
                max_documents,
                lambda: self._embedder(self.config.model_name, self.config.revision),
            )
            self.directory = Path(index_dir)
            self._legacy = None
            return meta

    def load(self, index_dir):
        directory = Path(index_dir)
        with self._lock:
            if not (directory / catalog.DATABASE).exists() and (directory / "metadata.json").is_file():
                from .vector_store import FaissVectorStore

                meta = json.loads((directory / "metadata.json").read_text("utf-8"))
                if meta["model_name"] != self.config.model_name:
                    raise ValueError(f"Legacy index requires model {meta['model_name']}")
                chunks = json.loads((directory / "chunks.json").read_text("utf-8"))
                encoder = self._embedder(meta["model_name"], self.config.revision)
                store = FaissVectorStore()
                store.load(directory)
                if store.index.ntotal != len(chunks):
                    raise ValueError("Legacy chunk and vector counts differ")
                self._legacy = Retriever(encoder, store, chunks)
                self._legacy_meta = {
                    **meta,
                    "default_mode": "dense",
                    "legacy": True,
                    "number_of_documents": len({c["document_id"] for c in chunks}),
                }
                meta = self._legacy_meta
            else:
                with closing(catalog.reader(directory)) as conn:
                    meta = catalog.manifest(conn)
                self._legacy = None
            self.directory = directory
            return meta

    def describe(self):
        if self.directory is None:
            raise RuntimeError("Load or build an index first")
        if self._legacy:
            return self._legacy_meta
        with closing(catalog.reader(self.directory)) as conn:
            return catalog.manifest(conn)

    def ask(self, question, top_k=None, *, mode=None, threshold=None, llm_model=None):
        started = perf_counter()
        question = question.strip()
        k = self.config.top_k if top_k is None else top_k
        if not question or len(question) > 2000 or not 1 <= k <= 25:
            raise ValueError("Supply a 1–2000 character question and top_k between 1 and 25")
        if mode is not None and mode not in MODES:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        with self._lock:
            if self.directory is None:
                raise RuntimeError("Load or build an index before asking questions")
            glossary_only = False
            if self._legacy:
                if mode not in (None, "dense"):
                    raise ValueError("Legacy indexes support dense mode only")
                mode, build_id = "dense", "legacy"
                hits = self._legacy.retrieve(question, k)
            else:
                with closing(catalog.reader(self.directory)) as conn:
                    meta = catalog.manifest(conn)
                    build_id = meta["build_id"]
                    glossary_only = list(meta["kinds"]) == ["glossary"]
                    mode = mode or meta["default_mode"]
                    query_vector = None
                    if mode != "lexical":
                        if not meta["vector_dimension"]:
                            raise ValueError("Build with --mode hybrid to enable dense retrieval")
                        encoder = self._embedder(meta["model_name"], meta["model_revision"])
                        if self._store_id != build_id:
                            self._store = catalog.vector_store(conn)
                            self._store_id = build_id
                        query_vector = encoder.encode([question])[0]
                    hits = search(conn, question, mode, k, self._store, query_vector)
            result = extract(
                question,
                hits,
                mode,
                POLICY[mode] if threshold is None else threshold,
                self.config.answer_sentences,
                glossary_only,
            )
        if llm_model:
            from .synthesis import synthesize

            result = synthesize(question, hits, result, llm_model)
        else:
            result["generation_status"] = "extractive"
        return {
            "question": question,
            "requested_model": llm_model,
            "mode": mode,
            "build_id": build_id,
            **result,
            "retrieved_chunks": hits,
            "latency_ms": (perf_counter() - started) * 1000,
        }
