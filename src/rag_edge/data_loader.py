import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from .preprocessing import clean_text, definition_text

SUFFIXES = {".txt", ".md", ".json", ".jsonl"}


def nws_id(term):
    return "nws:" + quote(clean_text(term).casefold(), safe="")


def _string(row, key):
    value = row.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return clean_text(value)


def _document(row, source, position, kind):
    if not isinstance(row, dict):
        raise ValueError("expected an object")
    meta = {"source": source, "record": position}
    if kind == "glossary":
        title = _string(row, "term")
        body = definition_text(_string(row, "definition"))
        doc_id = nws_id(title)
        meta.update(
            kind="glossary", url="https://forecast.weather.gov/glossary.php?word=" + quote(title, safe="")
        )
    elif "text" in row:
        title = _string(row, "title") or source
        body = _string(row, "text")
        doc_id = _string(row, "id") or f"{source}#line-{position}"
        meta.update(kind="document", url=_string(row, "url"))
    else:
        title = _string(row, "headline")
        description = _string(row, "short_description")
        if not title and not description:
            raise ValueError("expected headline or short_description")
        title = title or description
        body = " ".join(dict.fromkeys(filter(None, (title, description))))
        link = _string(row, "link")
        date = _string(row, "date")
        identity = link or f"{title}\n{date}"
        doc_id = "news:" + hashlib.sha256(identity.encode()).hexdigest()
        meta.update(
            kind="news",
            url=link,
            date=date,
            category=_string(row, "category"),
            authors=_string(row, "authors"),
        )
    if not title or not body:
        raise ValueError("empty title or text")
    return {"id": doc_id, "title": title, "text": body, "metadata": meta}


def _records(path, source):
    if path.suffix.casefold() in {".txt", ".md"}:
        yield (
            1,
            {"id": source, "title": path.stem.replace("_", " "), "text": path.read_text("utf-8-sig")},
            "text",
        )
        return
    if path.suffix.casefold() == ".json":
        # News v3 uses a .json extension for JSON Lines. Its first line is a complete object.
        with path.open(encoding="utf-8-sig") as stream:
            first = next((line for line in stream if line.strip()), "")
            try:
                first_row = json.loads(first)
            except json.JSONDecodeError:
                first_row = None
            data = first_row
            if first_row is None and first.lstrip().startswith("{"):
                stream.seek(0)
                try:
                    data = json.load(stream)
                except json.JSONDecodeError:
                    # A malformed first JSONL record is quarantined by the line reader below.
                    data = None
                if isinstance(data, dict) and "glossary" not in data:
                    yield 1, data, "jsonl"
                    return
            if isinstance(data, dict) and "glossary" in data:
                if not isinstance(data["glossary"], list):
                    raise ValueError(f"{source}: expected a glossary array")
                for n, row in enumerate(data["glossary"], 1):
                    yield n, row, "glossary"
                return
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    yield n, None, "invalid_json"
                else:
                    yield n, row, "jsonl"


@dataclass
class Batch:
    documents: dict = field(default_factory=dict)
    rejects: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)
    seen: int = 0
    duplicates: int = 0
    merged: int = 0

    @property
    def quality(self):
        return {
            "records_seen": self.seen,
            "documents": len(self.documents),
            "duplicates": self.duplicates,
            "merged_definitions": self.merged,
            "rejected": len(self.rejects),
        }


@dataclass(frozen=True)
class SourceFile:
    name: str
    path: Path
    sha256: str
    signature: tuple


def _signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def source_snapshot(source):
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Source does not exist: {path}")
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    result = []
    for file in files:
        if not file.is_file() or file.suffix.casefold() not in SUFFIXES:
            continue
        name = file.relative_to(path).as_posix() if path.is_dir() else file.name
        signature = _signature(file)
        with file.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if _signature(file) != signature:
            raise ValueError(f"{name} changed during hashing. Retry the build.")
        result.append(SourceFile(name, file, checksum, signature))
    return result


def read_batch(source, max_documents=None, *, files=None):
    if max_documents is not None and max_documents <= 0:
        raise ValueError("max_documents must be positive")
    files = source_snapshot(source) if files is None else files
    batch = Batch(inputs={item.name: item.sha256 for item in files})
    seen_definitions = set()
    for item in files:
        file, name = item.path, item.name
        for position, row, kind in _records(file, name):
            batch.seen += 1
            try:
                if kind == "invalid_json":
                    raise ValueError("invalid JSON")
                doc = _document(row, name, position, kind)
                key = doc["id"]
                previous = batch.documents.get(key)
                if previous is None:
                    batch.documents[key] = doc
                elif (key, doc["text"]) in seen_definitions:
                    batch.duplicates += 1
                elif kind == "glossary" and previous["metadata"]["kind"] == "glossary":
                    previous["text"] += " " + doc["text"]
                    previous["metadata"].setdefault("additional_records", []).append(position)
                    batch.merged += 1
                else:
                    raise ValueError("conflicting document ID")
                seen_definitions.add((key, doc["text"]))
            except ValueError as exc:
                batch.rejects.append({"source": name, "record": position, "reason": str(exc)})
            if max_documents is not None and len(batch.documents) == max_documents:
                break
        if _signature(file) != item.signature:
            raise ValueError(f"{name} changed during ingestion. Retry the build.")
        if max_documents is not None and len(batch.documents) == max_documents:
            break
    if not batch.documents:
        reason = batch.rejects[0]["reason"] if batch.rejects else "empty or unsupported input"
        raise ValueError(f"No supported non-empty documents found in {source} ({reason})")
    return batch


def load_documents(source, max_documents=None):
    return list(read_batch(source, max_documents).documents.values())
