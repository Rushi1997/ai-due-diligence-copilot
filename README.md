# Due Diligence Copilot

A local assistant for reading a company’s filings, financial statements, investor presentations, and market reports. You pick a company and ask for an executive summary, a risk assessment, growth opportunities, or your own question. The page stays blank until you press Search. The answer is a short memo of sentences copied from the passages the search retrieved, each one labeled with its document and section. A figure appears in the memo only when a source states it. There is no language model writing the brief.

Open **How these passages were retrieved** under a memo to see, for each candidate passage, its keyword rank, embedding rank, fused rank, and cross-encoder rank.

## How a search works

1. Documents live as Markdown, text, or PDF files under `corpus/<company>/`. A Markdown file can start with a `#` title and `##` sections. A filename prefix such as `filing__` sets the source type. Optional YAML front matter can set `source_type` instead.
2. At startup each section is cut into passages of about 900 characters, split on sentence boundaries. PDF text is extracted with `pypdf`.
3. Two searches run over the company’s passages. Okapi BM25 (`k1` 1.2, `b` 0.75) ranks shared words, after a light plural fold and a short stopword list. `BAAI/bge-small-en-v1.5` embeds every passage once, embeds the question with `query_embed`, and ranks by cosine similarity.
4. Reciprocal rank fusion (`k` 60) adds `1/(60 + rank)` from both lists into one score.
5. The top 8 fused passages go to the cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2`, which scores the question against each passage.
6. The memo keeps up to 5 verbatim sentences from those passages. Repeated sentences and repeated dollar figures are dropped. After three quotes, a later sentence has to share words with the question (a risk sentence can also qualify by matching a risk theme such as debt, litigation, or regulation). Growth memos use only the top 3 re-ranked passages, so a later risk factor does not crowd out the outlook.

Summary, risk, and growth buttons only fill the question. Search is what runs this pipeline.

## Architecture

The browser, the server, and the index are three pieces. Everything listens on `127.0.0.1`.

```mermaid
flowchart LR
  page["static/index.html"]
  server["server.py"]
  engine["engine.py Index"]
  disk["corpus/ company files"]
  page -->|"POST /api/analyze"| server
  page -->|"POST /api/upload"| server
  page -->|"GET /api/meta and /library"| server
  server --> engine
  disk --> engine
  engine --> disk
```

| Piece | Role |
| --- | --- |
| `static/index.html` | The page. Add a company, choose a document type, upload several files, ask a question, and read the memo. **Library** opens `/library` in a new tab and lists every indexed document. |
| `server.py` | Python’s `ThreadingHTTPServer`. Serves the page, `GET /api/meta`, `POST /api/analyze`, and `POST /api/upload`. Analyze and upload share one lock so a re-index does not run during a search. Tries ports 8765 through 8774. |
| `engine.py` | Loads the corpus, builds BM25 plus the embedding matrix, fuses ranks, re-ranks the shortlist, and writes the quoted memo. |
| `corpus/` | One folder per company. Sample sets for HelioGrid and Meridian Health are included. |
| `test_engine.py` | Checks ranking, PDF text, uploads, and that a company filter does not quote the other company. |

An upload writes the files into `corpus/<company>/`, then re-embeds the whole corpus with the models already in memory. Document types are filing, financial statements, investor presentation, market report, or mixed. **Others** asks for a file name: one file is saved under that name, and several files get that name in front of each original name.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python server.py
```

Open the URL the server prints. The first launch downloads the two models. Dependencies are `fastembed` and `pypdf`. No API key.

You can also drop files under `corpus/<company>/` and restart.

```bash
.venv/bin/python test_engine.py
```
