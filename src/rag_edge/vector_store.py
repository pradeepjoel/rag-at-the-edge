from pathlib import Path

import numpy as np


class FaissVectorStore:
    def __init__(self):
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("Install faiss-cpu from requirements.txt") from exc
        self.faiss = faiss
        faiss.omp_set_num_threads(1)
        self.index = None

    def build(self, vectors):
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("Expected a non-empty 2D vector matrix")
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.index = self.faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query_vector, top_k):
        if self.index is None:
            raise RuntimeError("Index has not been loaded or built")
        query = np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32")
        self.faiss.omp_set_num_threads(1)
        scores, ids = self.index.search(query, min(top_k, self.index.ntotal))
        return scores[0], ids[0]

    def save(self, directory):
        if self.index is None:
            raise RuntimeError("No index to save")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(directory / "index.faiss"))

    def load(self, directory):
        path = Path(directory) / "index.faiss"
        if not path.exists():
            raise FileNotFoundError(path)
        self.index = self.faiss.read_index(str(path))
