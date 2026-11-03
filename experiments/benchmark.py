import argparse, json, platform, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rag_edge.config import RAGConfig
from rag_edge.pipeline import RAGPipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="experiments/results/benchmark.json")
    parser.add_argument("--question", default="What is retrieval augmented generation?")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rag = RAGPipeline(RAGConfig())
    index_dir = ROOT / "artifacts" / "benchmark_index"
    start = time.perf_counter()
    metadata = rag.index(args.source, index_dir)
    indexing = time.perf_counter() - start
    latencies = []
    for _ in range(max(1, args.repeats)):
        t = time.perf_counter()
        rag.ask(args.question)
        latencies.append((time.perf_counter() - t) * 1000)
    result = {"platform": platform.platform(), "python": sys.version,
              "model": metadata["model_name"], "chunks": metadata["number_of_chunks"],
              "indexing_seconds": indexing, "query_latency_ms": latencies,
              "mean_query_latency_ms": sum(latencies) / len(latencies),
              "faiss_index_size_bytes": (index_dir / "index.faiss").stat().st_size,
              "note": "FAISS index file size only; not total model footprint or peak RAM."}
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved: {output}")

if __name__ == "__main__":
    main()
