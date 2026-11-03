from dataclasses import dataclass

@dataclass
class RAGConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 120
    chunk_overlap: int = 30
    top_k: int = 4
    answer_sentences: int = 3

    def validate(self):
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        if self.top_k <= 0 or self.answer_sentences <= 0:
            raise ValueError("top_k and answer_sentences must be positive")
