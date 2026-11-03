import re

def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]

class ExtractiveGenerator:
    def __init__(self, embedder, max_sentences=3):
        self.embedder, self.max_sentences = embedder, max_sentences

    def generate(self, query, retrieved_chunks):
        candidates, seen = [], set()
        for chunk in retrieved_chunks:
            for sentence in split_sentences(chunk["text"]):
                key = sentence.casefold()
                if len(sentence.split()) >= 4 and key not in seen:
                    seen.add(key)
                    candidates.append({"text": sentence, "source": chunk["document_id"],
                                       "chunk_id": chunk["chunk_id"]})
        if not candidates:
            return {"answer": "No sufficiently informative sentence was found in the retrieved context.",
                    "sentences": [], "sources": []}
        vectors = self.embedder.encode([c["text"] for c in candidates])
        query_vector = self.embedder.encode([query])[0]
        scores = vectors @ query_vector
        ranked = sorted(zip(scores, candidates), key=lambda pair: float(pair[0]), reverse=True)
        selected = [item for _, item in ranked[:self.max_sentences]]
        sources = list(dict.fromkeys(item["source"] for item in selected))
        return {"answer": " ".join(item["text"] for item in selected),
                "sentences": selected, "sources": sources}
