import numpy as np

class SentenceEmbedder:
    def __init__(self, model_name):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install project dependencies with pip install -r requirements.txt") from exc
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def encode(self, texts, batch_size=32):
        if not texts:
            return np.empty((0, 0), dtype="float32")
        vectors = self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                    normalize_embeddings=True, show_progress_bar=len(texts) > 32)
        return np.asarray(vectors, dtype="float32")
