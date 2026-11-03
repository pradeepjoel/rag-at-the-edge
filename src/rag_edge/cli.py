import argparse
import json
from .config import RAGConfig
from .pipeline import RAGPipeline

def main():
    parser = argparse.ArgumentParser(description="Local extractive RAG at the Edge")
    commands = parser.add_subparsers(dest="command", required=True)
    p_index = commands.add_parser("index")
    p_index.add_argument("--source", required=True)
    p_index.add_argument("--index-dir", default="artifacts/index")
    p_index.add_argument("--max-documents", type=int)
    p_index.add_argument("--chunk-size", type=int, default=120)
    p_index.add_argument("--chunk-overlap", type=int, default=30)
    p_index.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p_ask = commands.add_parser("ask")
    p_ask.add_argument("--index-dir", default="artifacts/index")
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--top-k", type=int, default=4)
    p_ask.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()
    config = RAGConfig(model_name=args.model,
                       chunk_size=getattr(args, "chunk_size", 120),
                       chunk_overlap=getattr(args, "chunk_overlap", 30),
                       top_k=getattr(args, "top_k", 4))
    rag = RAGPipeline(config)
    if args.command == "index":
        print(json.dumps(rag.index(args.source, args.index_dir, args.max_documents), indent=2))
    else:
        rag.load(args.index_dir)
        result = rag.ask(args.question, args.top_k)
        print("\nANSWER\\n" + result["answer"])
        print("\nSOURCES")
        for source in result["sources"]:
            print("- " + source)
        print("\nRETRIEVED CHUNKS")
        for chunk in result["retrieved_chunks"]:
            print(f"[{chunk['score']:.4f}] {chunk['document_id']}: {chunk['text']}")

if __name__ == "__main__":
    main()
