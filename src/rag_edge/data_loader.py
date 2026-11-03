import json
from pathlib import Path

def _record_text(record):
    fields = [("Headline", "headline"), ("Description", "short_description"),
              ("Category", "category"), ("Authors", "authors"),
              ("Date", "date"), ("Link", "link")]
    return "\n".join(f"{label}: {record[key]}" for label, key in fields if record.get(key))

def load_documents(source, max_documents=None):
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Source does not exist: {path}")
    paths = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    docs = []
    for file in paths:
        suffix = file.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = file.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                docs.append({"id": str(file), "text": text, "metadata": {"source": str(file)}})
        elif suffix in {".json", ".jsonl"}:
            with file.open(encoding="utf-8", errors="replace") as stream:
                for line_no, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON at {file}:{line_no}: {exc}") from exc
                    if isinstance(row, dict):
                        text = _record_text(row).strip()
                        if text:
                            docs.append({"id": f"{file}#line-{line_no}", "text": text,
                                         "metadata": {"source": str(file), "line": line_no,
                                                      "category": row.get("category", ""),
                                                      "date": row.get("date", "")}})
                    if max_documents is not None and len(docs) >= max_documents:
                        return docs[:max_documents]
        if max_documents is not None and len(docs) >= max_documents:
            return docs[:max_documents]
    if not docs:
        raise ValueError(f"No supported non-empty documents found in {path}")
    return docs
