import json
from pathlib import Path
from .config import RAGConfig
from .data_loader import load_documents
from .chunking import build_chunks
from .embeddings import SentenceEmbedder
from .vector_store import FaissVectorStore
from .retrieval import Retriever
from .generation import ExtractiveGenerator

class RAGPipeline:
    def __init__(self, config=None):
        self.config = config or RAGConfig()
        self.config.validate()
        self.embedder = SentenceEmbedder(self.config.model_name)
        self.store = FaissVectorStore()
        self.chunks, self.retriever = [], None

    def index(self, source, index_dir, max_documents=None):
        docs = load_documents(source, max_documents)
        self.chunks = build_chunks(docs, self.config.chunk_size, self.config.chunk_overlap)
        if not self.chunks:
            raise ValueError("No chunks generated")
        vectors = self.embedder.encode([c["text"] for c in self.chunks])
        self.store.build(vectors)
        directory = Path(index_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.store.save(directory)
        (directory / "chunks.json").write_text(json.dumps(self.chunks, indent=2, ensure_ascii=False), encoding="utf-8")
        metadata = {"model_name": self.config.model_name, "chunk_size": self.config.chunk_size,
                    "chunk_overlap": self.config.chunk_overlap, "number_of_chunks": len(self.chunks),
                    "vector_dimension": int(vectors.shape[1])}
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self.retriever = Retriever(self.embedder, self.store, self.chunks)
        return metadata

    def load(self, index_dir):
        directory = Path(index_dir)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata["model_name"] != self.config.model_name:
            raise ValueError(f"Index model is {metadata['model_name']}, configured model is {self.config.model_name}")
        self.chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        self.store.load(directory)
        self.retriever = Retriever(self.embedder, self.store, self.chunks)
        return metadata

    def ask(self, question, top_k=None):
        if self.retriever is None:
            raise RuntimeError("Load or build an index before asking questions")
        retrieved = self.retriever.retrieve(question, top_k or self.config.top_k)
        answer = ExtractiveGenerator(self.embedder, self.config.answer_sentences).generate(question, retrieved)
        return {"question": question, **answer, "retrieved_chunks": retrieved}
