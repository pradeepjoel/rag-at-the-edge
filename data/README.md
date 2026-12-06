# Source data and ingestion contract

## Bundled snapshot

`snapshots/nws-glossary.json` is the raw U.S. National Weather Service glossary API response retrieved on December 5, 2026. Each element of `glossary` has a headword and definition. It describes weather terminology at the snapshot date. The exact record count, source URL and SHA-256 are in the [snapshot receipt](snapshots/provenance.json). [Glossary API](https://api.weather.gov/glossary) · [NWS data use](https://www.weather.gov/disclaimer)

The source definitions are U.S. government material, subject to the source's stated exceptions. The NWS API describes its information as open data. The local index normalizes whitespace and HTML, merges entries, and can generate model-written paraphrases. Those transformations and the application are independent project work. [NWS API documentation](https://www.weather.gov/documentation/services-web-api) · [NWS usage terms](https://www.weather.gov/disclaimer)

## Accepted inputs

| Input | Required fields | Identity and lineage |
|---|---|---|
| NWS glossary object | Array `glossary` with string `term` and `definition` | `nws:` plus the percent-encoded, case-folded headword. Citations link to the publisher's term lookup. Record positions start at 1. |
| UTF-8 `.txt` or `.md` | Non-empty text | Source-relative path, title from filename |
| Generic JSONL | String `text`. Optional `id`, `title` and `url` | Supplied ID or relative filename and line number |
| News Category JSONL, including `.json` extension | `headline` or `short_description` | Link hash, or headline and date hash. Author, date, category and link are retained as metadata. |

Index `data/sample_documents` for the four original RAG and edge-computing examples. For a custom JSONL collection the following record illustrates the format.

~~~json
{"id":"station-handbook","title":"Rain gauge inspection","text":"Station staff log the gauge reading each morning.","url":""}
~~~

## Record quality

The receipt reconciles `records_seen = documents + duplicates + merged_definitions + rejected`. Identical definitions under the same headword count once. Distinct definitions under that headword share a document and retain the extra source record positions. Malformed JSONL, invalid records, empty content and conflicting generic IDs receive a source, record number and reason in the `rejects` table. A build with zero valid documents fails before replacing the serving catalog.

## Refresh and inspect

~~~sh
uv run --frozen rag-edge fetch
uv run --frozen rag-edge index --source data/raw/nws-glossary.json --index-dir artifacts/refresh
uv run --frozen rag-edge status --index-dir artifacts/refresh
~~~

`status` displays the recorded hashes, counts, profile and first 100 rejections. For all rejections, query `SELECT * FROM rejects` in the catalog. Keep raw revisions when historical replay matters. The serving database represents the latest successful build.
