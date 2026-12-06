from dataclasses import dataclass

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODES = ("lexical", "dense", "hybrid")


@dataclass
class RAGConfig:
    model_name: str = MODEL
    chunk_size: int = 120
    chunk_overlap: int = 30
    top_k: int = 4
    answer_sentences: int = 2
    mode: str = "lexical"
    model_revision: str | None = None

    @property
    def revision(self):
        return self.model_revision or (REVISION if self.model_name == MODEL else None)

    def validate(self):
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
        if not 1 <= self.top_k <= 25 or self.answer_sentences < 1:
            raise ValueError("top_k must be 1–25 and answer_sentences must be positive")
        if self.mode not in MODES:
            raise ValueError(f"Unknown retrieval mode: {self.mode}")
