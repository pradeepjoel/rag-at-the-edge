import hashlib
import json
from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

GLOSSARY_URL = "https://api.weather.gov/glossary"


def fetch_snapshot(destination):
    request = Request(
        GLOSSARY_URL,
        headers={
            "User-Agent": "rag-at-the-edge/2 (educational glossary search)",
            "Accept": "application/ld+json",
        },
    )
    with urlopen(request, timeout=30) as response:
        payload = response.read()
    data = json.loads(payload)
    rows = data.get("glossary") if isinstance(data, dict) else None
    if (
        not isinstance(rows, list)
        or not rows
        or not all(
            isinstance(row, dict)
            and isinstance(row.get("term"), str)
            and isinstance(row.get("definition"), str)
            for row in rows
        )
    ):
        raise ValueError("The NWS response did not contain glossary records")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(payload)
            file.close()
            replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "source": GLOSSARY_URL,
        "path": str(target),
        "records": len(rows),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
