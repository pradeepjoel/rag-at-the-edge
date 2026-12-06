"""Replay a small local synthesis demonstration and check references against retrieved text."""

import argparse

from rag_edge.evaluation import write_report
from rag_edge.pipeline import RAGPipeline

QUESTIONS = [
    "What is a rain shadow?",
    "What is virga?",
    "How do a sea breeze and a land breeze differ?",
    "What is the dew point in Lyon right now?",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--index-dir", default="artifacts/weather")
    parser.add_argument("--output", default="artifacts/local-generation.json")
    args = parser.parse_args()
    engine = RAGPipeline()
    engine.load(args.index_dir)
    results = []
    for question in QUESTIONS:
        result = engine.ask(question, llm_model=args.model)
        chunks = {(c["document_id"], c["chunk_id"]): c["text"] for c in result["retrieved_chunks"]}
        row = {
            k: result[k]
            for k in (
                "question",
                "requested_model",
                "generation_status",
                "answer",
                "sentences",
                "build_id",
                "mode",
                "latency_ms",
            )
        }
        row["citations_resolve"] = (
            all(s["text"] in chunks[(s["source"], s["chunk_id"])] for s in result["sentences"])
            if result["sentences"]
            else None
        )
        print(f"{row['generation_status']}: {row['answer']}", flush=True)
        results.append(row)
    write_report(results, args.output)


if __name__ == "__main__":
    main()
