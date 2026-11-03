class Retriever:
    def __init__(self, embedder, vector_store, chunks):
        self.embedder, self.vector_store, self.chunks = embedder, vector_store, chunks

    def retrieve(self, query, top_k=4):
        query_vector = self.embedder.encode([query])[0]
        scores, ids = self.vector_store.search(query_vector, top_k)
        results = []
        for score, idx in zip(scores, ids):
            if idx >= 0:
                item = dict(self.chunks[int(idx)])
                item["score"] = float(score)
                results.append(item)
        return results
