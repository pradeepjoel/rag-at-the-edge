"""Tune abstention on development questions, then score held-out document and evidence labels."""

import hashlib
import json
import platform
import sqlite3
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import catalog
from .config import MODES
from .data_loader import nws_id

GRID = tuple(i / 20 for i in range(21))


def load_labels(path):
    rows = [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]
    ids, questions = set(), set()
    for row in rows:
        key = row["question"].strip().casefold()
        if row["id"] in ids or not key or key in questions:
            raise ValueError(f"Duplicate or empty question: {row['id']}")
        ids.add(row["id"])
        questions.add(key)
        if row["split"] not in {"dev", "test"}:
            raise ValueError("Labels must specify dev or test")
        row["gold"] = row.get("relevant_ids", [nws_id(t) for t in row.get("terms", [])])
        if bool(row["gold"]) != bool(row["evidence"]):
            raise ValueError("Answerable labels need both a relevant document and an evidence phrase")
    partitions = {split: [r for r in rows if r["split"] == split] for split in ("dev", "test")}
    for split, labels in partitions.items():
        if {bool(r["gold"]) for r in labels} != {False, True}:
            raise ValueError(f"{split} needs both answerable and unanswerable questions")
    dev_docs, test_docs = ({d for r in group for d in r["gold"]} for group in partitions.values())
    if dev_docs & test_docs:
        raise ValueError("A target document appears in both development and test labels")
    return partitions


def validate_evidence(directory, labels):
    with closing(catalog.reader(directory)) as conn:
        for label in labels:
            for gold in label["gold"]:
                row = conn.execute("SELECT body FROM documents WHERE id=?", (gold,)).fetchone()
                if not row or label["evidence"].casefold() not in row["body"].casefold():
                    raise ValueError(f"{label['id']}: missing document or evidence phrase for {gold}")


def observe(rag, label, mode, k):
    result = rag.ask(label["question"], k, mode=mode, threshold=0)
    hits = result["retrieved_chunks"]
    rank_ids = [hit["document_id"] for hit in hits]
    ranks = [i for i, doc in enumerate(rank_ids, 1) if doc in label["gold"]]
    spans = result["sentences"]
    chunks = {(c["document_id"], c["chunk_id"]): c["text"] for c in hits}
    verbatim = bool(spans) and all(s["text"] in chunks.get((s["source"], s["chunk_id"]), "") for s in spans)
    excerpt = " ".join(s["text"] for s in spans)
    evidence_hit = (
        bool(set(label["gold"]) & set(result["sources"]))
        and label["evidence"].casefold() in excerpt.casefold()
    )
    return {
        "id": label["id"],
        "kind": label["kind"],
        "question": label["question"],
        "gold": label["gold"],
        "expected_evidence": label["evidence"],
        "retrieved": rank_ids,
        "recall": len(ranks) / len(set(label["gold"])) if label["gold"] else None,
        "reciprocal_rank": 1 / min(ranks) if ranks else 0,
        "evidence_score": result["evidence_score"],
        "candidate_reason": result["reason"],
        "candidate_source": spans[0]["source"] if spans else None,
        "candidate_excerpt": excerpt,
        "candidate_verbatim": verbatim,
        "candidate_correct": evidence_hit and verbatim,
        "latency_ms": result["latency_ms"],
    }


def decision(row, threshold):
    answered = row["candidate_reason"] == "supported" and row["evidence_score"] >= threshold
    return {**row, "answered": answered, "correct_answer": answered and row["candidate_correct"]}


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    positives = [r for r in rows if r["gold"]]
    negatives = [r for r in rows if not r["gold"]]
    answered = [r for r in rows if r["answered"]]
    correct = sum(r["correct_answer"] for r in rows)
    return {
        "questions": len(rows),
        "answerable": len(positives),
        "unanswerable": len(negatives),
        "recall_at_k": ratio(sum(r["recall"] for r in positives), len(positives)),
        "mrr_at_k": ratio(sum(r["reciprocal_rank"] for r in positives), len(positives)),
        "answerable_success": ratio(correct, len(positives)),
        "unanswerable_abstention": ratio(sum(not r["answered"] for r in negatives), len(negatives)),
        "answered": len(answered),
        "answered_accuracy": ratio(correct, len(answered)),
        "citation_verbatim_rate": ratio(sum(r["candidate_verbatim"] for r in answered), len(answered)),
        "latency_p50_ms": catalog.percentile([r["latency_ms"] for r in rows], 0.50),
        "latency_p95_ms": catalog.percentile([r["latency_ms"] for r in rows], 0.95),
    }


def calibrate(rows):
    curve = []
    for threshold in GRID:
        scores = summarize([decision(row, threshold) for row in rows])
        utility = (scores["answerable_success"] + scores["unanswerable_abstention"]) / 2
        curve.append(
            {
                "threshold": threshold,
                "balanced_utility": utility,
                "answerable_success": scores["answerable_success"],
                "unanswerable_abstention": scores["unanswerable_abstention"],
            }
        )
    best = max(curve, key=lambda x: (x["balanced_utility"], x["threshold"]))
    return best["threshold"], curve


def environment():
    packages = {}
    for package in ("rag-at-the-edge", "numpy", "sentence-transformers", "torch", "faiss-cpu", "fastapi"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    return {
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "packages": packages,
    }


def evaluate(rag, questions, modes=None, k=5, dev_only=False):
    partitions = load_labels(questions)
    meta = rag.describe()
    if meta.get("legacy"):
        raise ValueError("Build a catalog to run the labeled benchmark")
    modes = modes or (MODES if meta["vector_dimension"] else ["lexical"])
    split = "dev" if dev_only else "test"
    validate_evidence(rag.directory, partitions["dev"])
    report = {
        "environment": environment(),
        "build_id": meta["build_id"],
        "inputs": meta["inputs"],
        "model_name": meta["model_name"],
        "model_revision": meta["model_revision"],
        "top_k": k,
        "labels_sha256": hashlib.sha256(Path(questions).read_bytes()).hexdigest(),
        "split": split,
        "thresholds": {},
        "calibration": {},
        "results": {},
    }
    for mode in modes:
        rag.ask(
            partitions["dev"][0]["question"], k, mode=mode
        )  # Exclude first-use loading from warm timings.
        dev = [observe(rag, label, mode, k) for label in partitions["dev"]]
        threshold, curve = calibrate(dev)
        report["thresholds"][mode] = threshold
        report["calibration"][mode] = curve
        if dev_only:
            observed = dev
        else:
            validate_evidence(rag.directory, partitions["test"])
            observed = [observe(rag, label, mode, k) for label in partitions["test"]]
        scored = [decision(r, threshold) for r in observed]
        kinds = sorted({r["kind"] for r in scored})
        report["results"][mode] = {
            "summary": summarize(scored),
            "slices": {kind: summarize([r for r in scored if r["kind"] == kind]) for kind in kinds},
            "questions": scored,
        }
    return report


def write_report(result, destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
