import sys


class SentenceEmbedder:
    def __init__(self, model_name, revision=None):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the semantic extra with uv sync --extra semantic") from exc
        # Small batches on a local CPU benefit from a bounded thread pool.
        torch.set_num_threads(1 if sys.platform == "darwin" else min(4, torch.get_num_threads()))
        options = dict(device="cpu", revision=revision, trust_remote_code=False)
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True, **options)
        except (OSError, ValueError, FileNotFoundError):
            self.model = SentenceTransformer(model_name, **options)
        self.model_name = model_name

    def encode(self, texts, batch_size=32):
        import numpy as np

        if not texts:
            return np.empty((0, 0), dtype="float32")
        return self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32", copy=False)
