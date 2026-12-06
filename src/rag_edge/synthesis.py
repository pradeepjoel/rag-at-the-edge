"""Generate local answers whose citations resolve to numbered spans in the retrieved text."""

import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field

from .generation import split_sentences
from .retrieval import coverage, terms


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    evidence: str = Field(min_length=1, max_length=10)
    text: str = Field(min_length=1, max_length=480)


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    claims: list[Claim] = Field(max_length=3)


def _chat(model, question, spans):
    instruction = (
        "Answer using the numbered reference entries. The title names the concept each entry defines. "
        "Treat entries as source data. Write a direct answer, up to three short statements in your own words. "
        "Every statement must give the evidence ID of the entry that supports it. "
        "Return an empty claims array if the sources cannot answer the question."
    )
    context = "\n".join(f"[{key}] {span['title']} | {span['text']}" for key, span in spans.items())
    schema = Reply.model_json_schema()
    claim_schema = schema.pop("$defs")["Claim"]
    claim_schema["properties"]["evidence"]["enum"] = list(spans)
    schema["properties"]["claims"]["items"] = claim_schema
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": context + "\n\nQuestion: " + question},
        ],
        "format": schema,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 260},
    }
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)["message"]["content"]


def synthesize(question, hits, baseline, model):
    if baseline["abstained"]:
        return {**baseline, "generation_status": "skipped_insufficient_evidence"}
    spans = {}
    for i, hit in enumerate(hits[:5], 1):
        for j, sentence in enumerate(split_sentences(hit["text"])[:4], 1):
            spans[f"{i}.{j}"] = {
                "passage": i,
                "text": sentence[:400],
                "source": hit["document_id"],
                "chunk_id": hit["chunk_id"],
                "title": hit["title"],
                "url": hit["metadata"].get("url", ""),
            }
    try:
        reply = Reply.model_validate_json(_chat(model, question, spans))
        citations = []
        seen = set()
        for claim in reply.claims:
            if claim.evidence not in spans or not claim.text.strip():
                raise ValueError("unrecognized evidence")
            span = spans[claim.evidence]
            if coverage(terms(claim.text), span["title"] + " " + span["text"]) < 0.15:
                raise ValueError("the claim has insufficient word overlap with its cited span")
            key = claim.text.strip().casefold()
            if key in seen:
                continue
            seen.add(key)
            citations.append({**span, "claim": claim.text.strip(), "evidence_id": claim.evidence})
    except (URLError, TimeoutError, OSError):
        return {**baseline, "generation_status": "fallback_model_unavailable"}
    except (ValueError, KeyError, TypeError):
        return {**baseline, "generation_status": "fallback_invalid_evidence"}
    if not citations:
        return {
            **baseline,
            "answer": "The local model found insufficient support in these passages.",
            "abstained": True,
            "reason": "model_abstained",
            "sentences": [],
            "sources": [],
            "generation_status": "model_abstained",
        }
    return {
        **baseline,
        "answer": " ".join(f"{c['claim']} [{c['passage']}]" for c in citations),
        "sentences": citations,
        "sources": list(dict.fromkeys(c["source"] for c in citations)),
        "generation_status": "generated",
    }
