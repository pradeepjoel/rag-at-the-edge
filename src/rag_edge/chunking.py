from .preprocessing import clean_text


def chunk_text(text, chunk_size=120, overlap=30):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    words = clean_text(text).split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(documents, chunk_size, overlap):
    output = []
    for doc in documents:
        for number, text in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            output.append(
                {
                    "chunk_id": len(output),
                    "document_id": doc["id"],
                    "text": text,
                    "metadata": doc.get("metadata", {}),
                    "chunk_number": number,
                }
            )
    return output
