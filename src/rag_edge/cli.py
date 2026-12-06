import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.error import URLError

from . import catalog
from .config import MODEL, MODES, RAGConfig
from .pipeline import RAGPipeline

DEFAULT_INDEX = "artifacts/weather"


def bundled(relative_path):
    package = Path(__file__).resolve().parent
    checkout = package.parents[1] / relative_path
    return checkout if checkout.is_file() else package / "resources" / Path(relative_path).name


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build, query and evaluate a local evidence index.")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="Download a fresh NWS glossary snapshot")
    fetch.add_argument("--output", default="data/raw/nws-glossary.json")
    index = commands.add_parser("index", help="Build or refresh a catalog transactionally")
    index.add_argument("--source", default=bundled("data/snapshots/nws-glossary.json"))
    index.add_argument("--max-documents", type=int)
    index.add_argument("--chunk-size", type=int, default=120)
    index.add_argument("--chunk-overlap", type=int, default=30)
    index.add_argument("--mode", choices=MODES, default="lexical")
    index.add_argument("--model", default=MODEL)
    index.add_argument("--revision")
    ask = commands.add_parser("ask", help="Ask a question with source citations")
    ask.add_argument("--question", required=True)
    ask.add_argument("--top-k", type=int, default=4)
    ask.add_argument("--mode", choices=MODES)
    ask.add_argument("--model", default=MODEL, help="Model name for legacy indexes")
    ask.add_argument("--json", action="store_true")
    status = commands.add_parser("status", help="Inspect lineage, quality and quarantined records")
    evaluate = commands.add_parser(
        "evaluate", help="Calibrate on development labels and score held-out questions"
    )
    evaluate.add_argument("--questions", default=bundled("evaluation/questions.jsonl"))
    evaluate.add_argument("--modes", nargs="+", choices=MODES)
    evaluate.add_argument("--top-k", type=int, default=5)
    evaluate.add_argument("--dev-only", action="store_true")
    evaluate.add_argument("--output", default="artifacts/evaluation.json")
    serve = commands.add_parser("serve", help="Serve the local search interface and HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    for command in (ask, serve):
        command.add_argument(
            "--llm-model", help="Enable citation-checked generation with a local Ollama model"
        )
    for command in (index, ask, status, evaluate, serve):
        command.add_argument("--index-dir", default=os.environ.get("RAG_EDGE_INDEX"))
    args = parser.parse_args(argv)
    if hasattr(args, "index_dir") and args.index_dir is None:
        args.index_dir = DEFAULT_INDEX
        old_default = Path("artifacts/index")
        if (
            args.command in {"ask", "serve", "status"}
            and not Path(DEFAULT_INDEX, catalog.DATABASE).exists()
            and (old_default / "metadata.json").is_file()
        ):
            args.index_dir = str(old_default)
    try:
        if args.command == "fetch":
            from .snapshot import fetch_snapshot

            out = fetch_snapshot(args.output)
        elif args.command == "index":
            config = RAGConfig(
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                mode=args.mode,
                model_name=args.model,
                model_revision=args.revision,
            )
            out = RAGPipeline(config).index(args.source, args.index_dir, args.max_documents)
        elif args.command == "serve":
            import uvicorn

            from .api import create_app

            uvicorn.run(create_app(args.index_dir, args.llm_model), host=args.host, port=args.port)
            return
        else:
            rag = RAGPipeline(RAGConfig(model_name=getattr(args, "model", MODEL)))
            out = rag.load(args.index_dir)
            if args.command == "ask":
                out = rag.ask(args.question, args.top_k, mode=args.mode, llm_model=args.llm_model)
                if not args.json:
                    print(out["answer"])
                    seen = set()
                    for s in out["sentences"]:
                        if s["source"] in seen:
                            continue
                        seen.add(s["source"])
                        print(f"\nSource: {s['title']}  |  {s['source']}  |  chunk {s['chunk_id']}")
                        if s["url"]:
                            print(s["url"])
                    print(
                        f"\n{out['mode']} · {out['latency_ms']:.1f} ms · {out['reason']} · {out['generation_status']}"
                    )
                    return
            elif args.command == "status" and not out.get("legacy"):
                with closing(catalog.reader(args.index_dir)) as conn:
                    out["rejected_records"] = [
                        dict(r) for r in conn.execute("SELECT * FROM rejects LIMIT 100")
                    ]
                out["catalog_bytes"] = (Path(args.index_dir) / catalog.DATABASE).stat().st_size
            elif args.command == "evaluate":
                from .evaluation import evaluate as run_evaluation
                from .evaluation import write_report

                report = run_evaluation(rag, args.questions, args.modes, args.top_k, args.dev_only)
                write_report(report, args.output)
                out = {
                    "file": args.output,
                    "split": report["split"],
                    "thresholds": report["thresholds"],
                    "results": {m: v["summary"] for m, v in report["results"].items()},
                }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    except (ValueError, FileNotFoundError, RuntimeError, sqlite3.Error, URLError) as exc:
        parser.exit(2, f"rag-edge: {exc}\n")


if __name__ == "__main__":
    main()
