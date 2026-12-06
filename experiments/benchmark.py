"""Measure a fresh build and a separate, fresh serving process on the local CPU."""

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter

from rag_edge import catalog
from rag_edge.config import MODES, RAGConfig
from rag_edge.evaluation import environment, write_report
from rag_edge.pipeline import RAGPipeline

DEFAULT_QUESTIONS = [
    "What is a rain shadow?",
    "Which instrument measures atmospheric pressure?",
    "What does virga mean?",
    "Which map line joins places with the same temperature?",
    "What is the dew point in Lyon right now?",
]


def peak_rss():
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def hardware():
    result = {"machine": platform.machine(), "processor": platform.processor() or None}
    if sys.platform == "darwin":
        result["processor"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        result["installed_ram_bytes"] = int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        )
    return result


def weight_size(meta):
    if not meta["model_name"]:
        return 0
    from huggingface_hub import try_to_load_from_cache

    for filename in ("model.safetensors", "pytorch_model.bin"):
        cached = try_to_load_from_cache(meta["model_name"], filename, revision=meta["model_revision"])
        if isinstance(cached, str):
            return Path(cached).stat().st_size
    return None


def measure_queries(directory, mode, questions, repeats):
    started = perf_counter()
    rag = RAGPipeline()
    rag.load(directory)
    rag.ask(questions[0], mode=mode)
    cold = (perf_counter() - started) * 1000
    latencies = []
    for i in range(repeats):
        start = perf_counter()
        rag.ask(questions[i % len(questions)], mode=mode)
        latencies.append((perf_counter() - start) * 1000)
    return {
        "first_load_and_answer_ms": cold,
        "warm_trials": repeats,
        "warm_latency_ms": latencies,
        "warm_mean_ms": mean(latencies),
        "warm_p50_ms": catalog.percentile(latencies, 0.5),
        "warm_p95_ms": catalog.percentile(latencies, 0.95),
        "serving_peak_rss_bytes": peak_rss(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/snapshots/nws-glossary.json")
    parser.add_argument("--mode", choices=MODES, default="lexical")
    parser.add_argument("--output", default="experiments/results/benchmark.json")
    parser.add_argument("--question", action="append", dest="questions")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--query-worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    questions = args.questions or DEFAULT_QUESTIONS
    if args.query_worker:
        print(json.dumps(measure_queries(args.query_worker, args.mode, questions, args.repeats)))
        return
    with tempfile.TemporaryDirectory() as directory:
        rag = RAGPipeline(RAGConfig(mode=args.mode))
        meta = rag.index(args.source, directory)
        rerun = rag.index(args.source, directory)
        build_peak = peak_rss()
        command = [
            sys.executable,
            __file__,
            "--query-worker",
            directory,
            "--mode",
            args.mode,
            "--repeats",
            str(args.repeats),
        ]
        for question in questions:
            command.extend(["--question", question])
        child = subprocess.run(command, capture_output=True, text=True)
        if child.returncode:
            raise SystemExit(f"Query worker exited with {child.returncode}\n{child.stderr}")
        result = {
            "environment": environment(),
            "hardware": hardware(),
            "build_id": meta["build_id"],
            "source_sha256": meta["inputs"],
            "mode": args.mode,
            "model": meta["model_name"],
            "revision": meta["model_revision"],
            "documents": meta["number_of_documents"],
            "chunks": meta["number_of_chunks"],
            "indexing_seconds": meta["elapsed_seconds"],
            "unchanged_rerun_seconds": rerun["elapsed_seconds"],
            "unchanged_vectors_encoded": rerun["vectors_encoded"],
            "catalog_bytes": (Path(directory) / catalog.DATABASE).stat().st_size,
            "encoder_weights_bytes": weight_size(meta),
            "indexing_peak_rss_bytes": build_peak,
            "questions": questions,
            **json.loads(child.stdout),
        }
        write_report(result, args.output)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in {"questions", "warm_latency_ms"}}, indent=2
            )
        )


if __name__ == "__main__":
    main()
