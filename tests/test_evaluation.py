import hashlib
import json
from pathlib import Path

import pytest

from rag_edge.evaluation import evaluate, load_labels, observe, summarize
from rag_edge.pipeline import POLICY, RAGPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_bundled_snapshot_and_heldout_report(tmp_path):
    p = RAGPipeline()
    source = ROOT / "data/snapshots/nws-glossary.json"
    provenance = json.loads((ROOT / "data/snapshots/provenance.json").read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == provenance["sha256"]
    meta = p.index(source, tmp_path)
    quality = meta["quality"]
    assert (
        sum(quality[k] for k in ("documents", "duplicates", "merged_definitions", "rejected"))
        == provenance["records"]
    )
    assert sum(item["count"] for item in meta["profile"]["word_histogram"]) == quality["documents"]
    report = evaluate(p, ROOT / "evaluation/questions.jsonl", ["lexical"])
    assert report["split"] == "test"
    assert report["thresholds"]["lexical"] == POLICY["lexical"]
    summary = report["results"]["lexical"]["summary"]
    assert summary["questions"] == 32 and summary["answerable"] == 24
    assert summary["recall_at_k"] >= 0.6
    assert summary["citation_verbatim_rate"] == 1


def test_retrieval_and_correct_evidence_are_scored_independently():
    class Engine:
        def ask(self, *args, **kwargs):
            return {
                "retrieved_chunks": [
                    {"document_id": "wrong", "chunk_id": 1, "text": "Other words."},
                    {"document_id": "target", "chunk_id": 2, "text": "Gold evidence."},
                ],
                "sentences": [{"source": "wrong", "chunk_id": 1, "text": "Other words."}],
                "sources": ["wrong"],
                "reason": "supported",
                "evidence_score": 0.8,
                "latency_ms": 1.5,
            }

    row = observe(
        Engine(),
        {
            "id": "test",
            "kind": "lookup",
            "question": "weather?",
            "gold": ["target"],
            "evidence": "gold evidence",
        },
        "lexical",
        5,
    )
    assert row["reciprocal_rank"] == 0.5 and row["recall"] == 1
    assert row["candidate_verbatim"] and not row["candidate_correct"]
    assert summarize([{**row, "answered": False, "correct_answer": False}])["answered_accuracy"] is None


def test_reject_leaking_labels(tmp_path):
    target = tmp_path / "labels"
    rows = []
    for split in ("dev", "test"):
        for n in (0, 1):
            rows.append(
                {
                    "id": split + str(n),
                    "question": f"Question {split} {n}?",
                    "split": split,
                    "terms": ["Rain"] if n else [],
                    "evidence": "water" if n else "",
                }
            )
    target.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="both development and test"):
        load_labels(target)
