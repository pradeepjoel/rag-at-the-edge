import json
import re

STOP = frozenset(
    """a an and are as at be by can do does for from how i in into is it me of on or that
the their there these this to what when where which who why with would you your called define definition
describe mean means term explain tell glossary refer refers defined meant word""".split()
)


def terms(text):
    words = re.findall(r"[^\W_]+", text)
    significant = [w.casefold() for w in words if w.casefold() not in STOP]
    # Some headwords (e.g. AS) are also stop words. Retain explicit uppercase abbreviations.
    if not significant:
        significant = [w.casefold() for w in words if w.isupper() and len(w) <= 5]
    return list(dict.fromkeys(significant))


def coverage(question_terms, text):
    # FTS uses the Porter tokenizer. This lighter normalization is for the evidence gate.
    def key(word):
        return word.removesuffix("s") if len(word) > 3 else word

    wanted = {key(t) for t in question_terms}
    present = {key(t) for t in re.findall(r"[^\W_]+", text.casefold())}
    return len(wanted & present) / len(wanted) if wanted else 0.0


def search(conn, question, mode, top_k, store=None, query_vector=None):
    query_terms = terms(question)
    if not query_terms:
        return []
    pool = max(32, 5 * top_k)
    lists = []
    lexical, dense = {}, {}
    if mode in {"lexical", "hybrid"}:
        expression = " OR ".join(f'"{word}"' for word in query_terms)
        rows = conn.execute(
            "SELECT rowid, bm25(search, 8, 1) AS score FROM search "
            "WHERE search MATCH ? ORDER BY score, rowid LIMIT ?",
            (expression, pool),
        )
        lexical = {row[0]: -row[1] for row in rows}
        # For a direct lookup, the glossary headword takes precedence over a mention in another entry.
        phrase = " ".join(query_terms)
        exact = conn.execute(
            "SELECT id FROM chunks WHERE title = ? COLLATE NOCASE AND chunk_number=0 ORDER BY id LIMIT 1",
            (phrase,),
        ).fetchone()
        if exact:
            key = exact[0]
            lexical = {key: lexical.get(key, 0.0), **lexical}
        lists.append(lexical)
    if mode in {"dense", "hybrid"}:
        scores, ids = store.search(query_vector, pool)
        dense = {int(i): float(s) for i, s in zip(ids, scores, strict=True) if i >= 0}
        lists.append(dense)
    if mode == "hybrid":
        ranks = {}
        for ranking in lists:
            for rank, i in enumerate(ranking, 1):
                ranks[i] = ranks.get(i, 0) + 1 / (60 + rank)
        ordered = sorted(ranks, key=lambda i: (-ranks[i], i))
    else:
        ranks = lists[0]
        ordered = list(ranks)
    if not ordered:
        return []
    placeholders = ",".join("?" for _ in ordered)
    rows = conn.execute(
        f"SELECT c.*, d.metadata FROM chunks c JOIN documents d ON d.id=c.document_id "
        f"WHERE c.id IN ({placeholders})",
        ordered,
    )
    by_id = {row["id"]: row for row in rows}
    distinct, results = set(), []
    for i in ordered:
        row = by_id[i]
        if row["document_id"] in distinct:
            continue
        distinct.add(row["document_id"])
        results.append(
            {
                "chunk_id": i,
                "document_id": row["document_id"],
                "title": row["title"],
                "text": row["text"],
                "chunk_number": row["chunk_number"],
                "metadata": json.loads(row["metadata"]),
                "score": ranks[i],
                "lexical_score": lexical.get(i),
                "dense_score": dense.get(i),
            }
        )
        if len(results) == top_k:
            break
    return results


class Retriever:
    """Reader for the original serialized FAISS + chunks.json index."""

    def __init__(self, embedder, vector_store, chunks):
        self.embedder, self.vector_store, self.chunks = embedder, vector_store, chunks

    def retrieve(self, query, top_k=4):
        scores, ids = self.vector_store.search(self.embedder.encode([query])[0], top_k)
        result = []
        for score, index in zip(scores, ids, strict=True):
            if index >= 0:
                chunk = self.chunks[int(index)]
                result.append(
                    {
                        **chunk,
                        "title": chunk.get("title", chunk["document_id"]),
                        "score": float(score),
                        "dense_score": float(score),
                        "lexical_score": None,
                    }
                )
        return result
