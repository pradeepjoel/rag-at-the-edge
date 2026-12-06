import re

from .retrieval import coverage, terms

LIVE = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|right now|currently|this (?:afternoon|evening|weekend)|next (?:week|weekend)|last night)\b",
    re.I,
)


def split_sentences(text):
    # Preserve source spans, including the punctuation in common glossary abbreviations.
    cuts = [0]
    for match in re.finditer(r"(?<=[.!?])\s+", text):
        prefix = text[: match.start()].casefold()
        if not prefix.endswith(("abbrev.", "approx.", "i.e.", "e.g.", "u.s.", "etc.")):
            cuts.append(match.end())
    cuts.append(len(text))
    return [text[a:b].strip() for a, b in zip(cuts, cuts[1:]) if text[a:b].strip()]


def extract(question, chunks, mode, threshold, max_sentences, glossary_only=False):
    picked, score = [], 0.0
    reason = "no_matching_evidence"
    if chunks:
        best = chunks[0]
        query_terms = terms(question)
        sentences = split_sentences(best["text"])
        lexical = coverage(query_terms, best["title"] + " " + best["text"])
        semantic = max(0.0, min(1.0, best.get("dense_score") or 0.0))
        score = {"lexical": lexical, "dense": semantic, "hybrid": (lexical + semantic) / 2}[mode]
        reason = "below_threshold"
        if glossary_only and LIVE.search(question):
            reason = "requires_time_specific_data"
        elif score >= threshold and sentences and query_terms:
            ranked = sorted(range(len(sentences)), key=lambda i: (-coverage(query_terms, sentences[i]), i))
            title_terms = set(terms(best["title"]))
            if (
                glossary_only
                and title_terms
                and title_terms <= set(query_terms)
                and best["chunk_number"] == 0
            ):
                # A headword often appears only in follow-up examples. Its definition leads the entry.
                take = list(range(min(max_sentences, len(sentences))))
            else:
                take = ranked[:max_sentences]
                if len(take) > 1:
                    take = [take[0], *(i for i in take[1:] if coverage(query_terms, sentences[i]) > 0)]
            for i in sorted(take):
                picked.append(
                    {
                        "text": sentences[i],
                        "source": best["document_id"],
                        "chunk_id": best["chunk_id"],
                        "title": best["title"],
                        "url": best["metadata"].get("url", ""),
                    }
                )
            reason = "supported"
    if picked:
        answer = picked[0]["title"] + " — " + " ".join(s["text"] for s in picked)
    elif reason == "requires_time_specific_data":
        answer = "This glossary contains definitions. It has no observations or forecasts for the requested time."
    else:
        answer = "The index did not return enough evidence to answer this question."
    return {
        "answer": answer,
        "abstained": not bool(picked),
        "reason": reason,
        "evidence_score": score,
        "threshold": threshold,
        "sentences": picked,
        "sources": list(dict.fromkeys(s["source"] for s in picked)),
    }
