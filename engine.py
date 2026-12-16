"""Hybrid retrieval and cited memos for the due diligence copilot.

Pipeline: section chunks → BM25 and embeddings → reciprocal rank fusion →
cross-encoder re-rank → a memo of verbatim sentences.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
POOL = 8
MEMO = 5

# ponytail: trailing-s fold, not a stemmer. Swap in one if the trace shows word-form misses.
STOP = frozenset(
    """a an the of and or to in for on with from by at as is are was were be been being
    that this it its their his her what which who how when where if into over than then
    about across after before between will just also such other than per""".split()
)

THEMES: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "risk": [
        ("Customer concentration", ("gridco", "customer", "payer", "hospital system")),
        ("Debt and liquidity", ("covenant", "revolv", "liquidity", "coverage", "borrowing", "term loan", "leverage")),
        ("Litigation and claims", ("class action", "malpractice", "accrual", "plaintiff")),
        ("Security", ("unauthorized", "forensic", "intrusion", "cyber")),
        ("Regulation", ("medicare", "medicaid", "payment", "proposed")),
    ],
    "growth": [
        ("Expansion", ("ercot", "bavaria", "pilot", "under construction", "14 clinic", "late-stage")),
        ("Outlook", ("guided", "guidance", "fiscal 2026", "range of")),
        ("Market", ("billion", "compound", "share", "industry")),
        ("Momentum", ("backlog", "subscription", "same-store", "visits")),
    ],
    "summary": [
        ("Results", ("revenue", "operating income", "net income", "margin")),
        ("Position", ("cash", "drawn", "term loan", "inventory", "backlog")),
        ("Outlook", ("guided", "fiscal 2026", "plans to", "expected")),
    ],
}

_FM = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)
_SENT = re.compile(r"(?<=[.!?])\s+")
SOURCE_LABEL = {
    "filing": "Filing",
    "financials": "Financial statements",
    "presentation": "Investor presentation",
    "market": "Market report",
    "document": "Document",
}


def norm_token(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    out = []
    for raw in re.findall(r"[a-z0-9]+", text.lower()):
        tok = norm_token(raw)
        if tok not in STOP:
            out.append(tok)
    return out


def rrf(rankings: list[list[int]], n: int, k: int = RRF_K) -> list[float]:
    """Fuse best-first rankings. Score is the sum of 1/(k+rank)."""
    scores = [0.0] * n
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] += 1.0 / (k + rank + 1)
    return scores


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = docs
        self.n = len(docs)
        self.avg = (sum(len(d) for d in docs) / self.n) if self.n else 0.0
        df: dict[str, int] = {}
        for doc in docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query: list[str]) -> list[float]:
        out = [0.0] * self.n
        if not query or self.avg == 0:
            return out
        for i, doc in enumerate(self.docs):
            if not doc:
                continue
            tf: dict[str, int] = {}
            for term in doc:
                tf[term] = tf.get(term, 0) + 1
            score = 0.0
            for term in query:
                if term not in tf:
                    continue
                num = tf[term] * (self.k1 + 1)
                den = tf[term] + self.k1 * (1 - self.b + self.b * len(doc) / self.avg)
                score += self.idf.get(term, 0.0) * num / den
            out[i] = score
        return out


@dataclass
class Chunk:
    id: str
    company: str
    title: str
    source_type: str
    section: str
    text: str
    file: str

    def passage(self) -> str:
        return f"{self.section}. {self.text}"


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join((page.extract_text() or "") for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    match = _FM.match(text)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, text[match.end() :]


def _sections(text: str, fallback: str) -> tuple[str, list[tuple[str, str]]]:
    lines = text.strip().splitlines()
    title = fallback
    start = 0
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        start = 1
    rest = "\n".join(lines[start:]).strip()
    if not rest:
        return title, []
    sections = []
    for part in re.split(r"\n(?=## )", rest):
        part = part.strip()
        if not part:
            continue
        if part.startswith("## "):
            head, _, body = part.partition("\n")
            sections.append((head[3:].strip(), body.strip()))
        else:
            sections.append((title, part))
    packed: list[tuple[str, str]] = []
    for section, body in sections:
        packed.extend((section, piece) for piece in _windows(body))
    return title, packed


def _windows(body: str, limit: int = 900) -> list[str]:
    body = body.strip()
    if not body:
        return []
    if len(body) <= limit:
        return [body]
    parts = _SENT.split(body)
    out, cur = [], ""
    for part in parts:
        if cur and len(cur) + len(part) + 1 > limit:
            out.append(cur.strip())
            cur = part
        else:
            cur = f"{cur} {part}".strip()
    if cur.strip():
        out.append(cur.strip())
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}
KINDS = {"filing", "financials", "presentation", "market", "document"}


def clean_company(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip()
    if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .&'-]{0,79}", name):
        raise ValueError("Use letters, numbers, and spaces for the company name.")
    return name


def clean_filename(name: str) -> str:
    base = Path(name).name.replace("\x00", "")
    base = re.sub(r"[^A-Za-z0-9._ -]+", "-", base).strip(" .-")
    if not base or base.startswith(".") or len(base) > 120:
        raise ValueError(f"Cannot use the file name {name!r}.")
    return base


def _named_other(label: str, original: str, many: bool) -> str:
    """One file keeps the typed name. Several files share it as a prefix."""
    suffix = Path(original).suffix.lower()
    given = Path(label).suffix.lower()
    if many:
        stem = Path(label).stem if given in SUFFIXES else label
        stem = clean_filename(stem)
        if Path(stem).suffix.lower() in SUFFIXES:
            stem = Path(stem).stem
        return f"{stem}__{original}"
    if given in SUFFIXES:
        return clean_filename(label)
    return clean_filename(f"{label}{suffix}")


def ingest_files(
    corpus: Path,
    company: str,
    kind: str,
    files: list[tuple[str, bytes]],
    other_name: str = "",
) -> list[str]:
    """Write uploads under corpus/<company>/ and return the saved file names."""
    company = clean_company(company)
    label = ""
    if kind == "other":
        label = re.sub(r"\s+", " ", other_name).strip().replace("__", " ")
        if not label or len(label) > 80:
            raise ValueError("Enter a file name.")
    elif kind not in KINDS:
        raise ValueError("Choose what kind of documents these are.")
    if not files:
        raise ValueError("Choose at least one file.")
    many = len(files) > 1
    folder = corpus / company
    folder.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    try:
        for name, data in files:
            if len(data) > 12_000_000:
                raise ValueError(f"{name} is larger than 12 MB.")
            filename = clean_filename(name)
            if Path(filename).suffix.lower() not in SUFFIXES:
                raise ValueError(f"{filename} needs to be a PDF, Markdown, or text file.")
            if kind == "other":
                filename = _named_other(label, filename, many)
            elif kind != "document" and "__" not in Path(filename).stem:
                filename = f"{kind}__{filename}"
            path = folder / filename
            stem, suffix = path.stem, path.suffix
            n = 2
            while path.exists():
                path = folder / f"{stem}-{n}{suffix}"
                n += 1
            path.write_bytes(data)
            saved.append(path)
            if not read_text(path).strip():
                raise ValueError(f"{name} has no extractable text.")
    except Exception:
        for path in saved:
            path.unlink(missing_ok=True)
        raise
    return [path.name for path in saved]


def load_chunks(corpus: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    files = [
        path
        for path in sorted(corpus.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in SUFFIXES
        and not path.name.startswith((".", "_"))
    ]
    for path in files:
        company = path.parent.name if path.parent != corpus else "Unsorted"
        meta, body = _front_matter(read_text(path))
        source = meta.get("source_type")
        if not source and "__" in path.stem:
            source = path.stem.split("__", 1)[0]
        source = source or "document"
        title, sections = _sections(body, path.stem.replace("_", " "))
        rel = path.relative_to(corpus).as_posix()
        for n, (section, text) in enumerate(sections, start=1):
            chunks.append(
                Chunk(
                    id=f"{_slug(company)}-{_slug(path.stem)}-{n:02d}",
                    company=company,
                    title=title,
                    source_type=source,
                    section=section,
                    text=text,
                    file=rel,
                )
            )
    if not chunks:
        raise SystemExit(f"No documents under {corpus}")
    return chunks


def sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENT.split(text.strip()) if len(part.strip()) >= 50]


def _theme(task: str, sentence: str) -> str:
    groups = THEMES.get(task) or [item for group in THEMES.values() for item in group]
    hay = sentence.lower()
    toks = set(tokenize(hay))
    best, hits = "Cited passage", 0
    for name, keys in groups:
        n = 0
        for key in keys:
            if " " in key:
                n += int(key in hay)
            else:
                stem = norm_token(key)
                n += int(stem in toks or any(tok.startswith(stem) for tok in toks))
        if n > hits:
            best, hits = name, n
    return best


_DOLLAR = re.compile(r"\$\d[\d,]*(?:\.\d+)?")


def _similar(a: str, b: str) -> bool:
    wa, wb = set(tokenize(a)), set(tokenize(b))
    if wa and wb and len(wa & wb) / len(wa | wb) > 0.55:
        return True
    da, db = set(_DOLLAR.findall(a)), set(_DOLLAR.findall(b))
    if not da or not db:
        return False
    if da == db:
        return True
    # ponytail: repeated headline revenue ($482.6 vs $482.6 and $409). Drop when figures mostly overlap.
    if "revenue" in a.lower() and "revenue" in b.lower() and len(da & db) / len(da | db) >= 0.5:
        return True
    return False


class Index:
    def __init__(self, chunks: list[Chunk], embedder, matrix: np.ndarray, reranker):
        self.chunks = chunks
        self.by_id = {chunk.id: chunk for chunk in chunks}
        self.embedder = embedder
        self.matrix = matrix
        self.reranker = reranker
        self.bm25 = BM25([tokenize(chunk.passage()) for chunk in chunks])

    @classmethod
    def load(cls, corpus: Path) -> Index:
        try:
            from fastembed import TextEmbedding
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise SystemExit(
                "Missing fastembed. Run: .venv/bin/pip install -r requirements.txt"
            ) from exc
        chunks = load_chunks(corpus)
        print(f"Loading {EMBED_MODEL} and {RERANK_MODEL}...", flush=True)
        embedder = TextEmbedding(model_name=EMBED_MODEL)
        rows = [
            np.asarray(vec, dtype=np.float32).ravel()
            for vec in embedder.embed([chunk.passage() for chunk in chunks])
        ]
        matrix = np.vstack(rows)
        matrix /= np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9, None)
        reranker = TextCrossEncoder(model_name=RERANK_MODEL)
        return cls(chunks, embedder, matrix, reranker)

    def reindex(self, corpus: Path) -> None:
        # ponytail: re-embeds the whole corpus on upload. Embed only the new files if this gets slow.
        chunks = load_chunks(corpus)
        rows = [
            np.asarray(vec, dtype=np.float32).ravel()
            for vec in self.embedder.embed([chunk.passage() for chunk in chunks])
        ]
        matrix = np.vstack(rows)
        matrix /= np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9, None)
        self.chunks = chunks
        self.by_id = {chunk.id: chunk for chunk in chunks}
        self.matrix = matrix
        self.bm25 = BM25([tokenize(chunk.passage()) for chunk in chunks])

    @property
    def companies(self) -> list[str]:
        return sorted({chunk.company for chunk in self.chunks})

    def documents(self) -> list[dict]:
        seen, docs = set(), []
        for chunk in self.chunks:
            if chunk.file in seen:
                continue
            seen.add(chunk.file)
            docs.append(
                {
                    "company": chunk.company,
                    "title": chunk.title,
                    "source_type": chunk.source_type,
                    "file": chunk.file,
                }
            )
        return docs

    def _dense(self, query: str) -> list[float]:
        query_vec = np.asarray(next(self.embedder.query_embed(query)), dtype=np.float32).ravel()
        query_vec /= np.linalg.norm(query_vec) + 1e-9
        return (self.matrix @ query_vec).tolist()

    def analyze(self, company: str | None, task: str, query: str) -> dict:
        query = query.strip()
        if not query:
            raise ValueError("Enter a question.")
        if company and company not in self.companies:
            raise ValueError(f"Unknown company: {company}")
        # ponytail: full scan of one company. Inverted index + ANN when the corpus leaves the thousands.
        ids = [i for i, chunk in enumerate(self.chunks) if not company or chunk.company == company]
        lexical = self.bm25.scores(tokenize(query))
        semantic = self._dense(query)
        by_lex = sorted(ids, key=lambda i: lexical[i], reverse=True)
        by_sem = sorted(ids, key=lambda i: semantic[i], reverse=True)
        fused = rrf([by_lex, by_sem], len(self.chunks))
        pool = sorted(ids, key=lambda i: (fused[i], semantic[i]), reverse=True)[:POOL]
        # ponytail: cross-encoder sees the fusion shortlist only. Raise POOL for recall, never the whole corpus.
        passages = [self.chunks[i].passage() for i in pool]
        rerank = [float(score) for score in self.reranker.rerank(query, passages)]
        order = sorted(range(len(pool)), key=lambda j: rerank[j], reverse=True)
        lex_rank = {doc: rank + 1 for rank, doc in enumerate(by_lex)}
        sem_rank = {doc: rank + 1 for rank, doc in enumerate(by_sem)}
        fuse_rank = {
            doc: rank + 1
            for rank, doc in enumerate(sorted(ids, key=lambda i: fused[i], reverse=True))
        }
        ranked = [pool[j] for j in order]
        items = _memo(self.chunks, ranked, rerank, order, task, query)
        used = {item["citation"]["id"] for item in items}
        trace = []
        for rerank_rank, j in enumerate(order, start=1):
            chunk = self.chunks[pool[j]]
            trace.append(
                {
                    "id": chunk.id,
                    "company": chunk.company,
                    "title": chunk.title,
                    "section": chunk.section,
                    "source_type": chunk.source_type,
                    "file": chunk.file,
                    "text": chunk.text,
                    "bm25_rank": lex_rank[pool[j]],
                    "dense_rank": sem_rank[pool[j]],
                    "fusion_rank": fuse_rank[pool[j]],
                    "rerank_rank": rerank_rank,
                    "rerank": round(rerank[j], 3),
                    "used": chunk.id in used,
                }
            )
        label = company or "All companies"
        titles = {
            "summary": f"Executive summary — {label}",
            "risk": f"Risk assessment — {label}",
            "growth": f"Growth opportunities — {label}",
            "ask": f"From the sources — {label}",
        }
        intros = {
            "summary": "Each statement is quoted from a retrieved passage. Theme labels only group those quotes.",
            "risk": "Each statement is quoted from a retrieved passage. Theme labels only group those quotes.",
            "growth": "Each statement is quoted from a retrieved passage. Theme labels only group those quotes.",
            "ask": "Each statement is quoted from a retrieved passage.",
        }
        return {
            "title": titles.get(task, titles["ask"]),
            "intro": intros.get(task, intros["ask"]),
            "company": label,
            "task": task,
            "query": query,
            "considered": len(ids),
            "pool": len(pool),
            "items": items,
            "trace": trace,
        }


def _memo(chunks, ranked, rerank, order, task, query) -> list[dict]:
    # ponytail: sections here open with the finding, so the memo takes that sentence
    # and at most one more. Sentence-level rerank if a passage stops opening that way.
    qtoks = set(tokenize(query))
    score_of = {ranked[n]: rerank[j] for n, j in enumerate(order)}
    chosen: list[dict] = []

    def usable(quote: str, overlap: int, theme: str) -> bool:
        if any(_similar(quote, prev["quote"]) for prev in chosen):
            return False
        # Risk labels are specific (Medicare, malpractice, the covenant). Other tasks
        # have to share a query word once three quotes are already in, or a cash-flow
        # heading would drag in an unrelated sentence.
        if overlap == 0 and len(chosen) >= 3 and not (task == "risk" and theme != "Cited passage"):
            return False
        # A sentence with no figure and only one shared word is usually narration
        # ("the cash flow statement presents..."), not a finding.
        if (
            len(chosen) >= 3
            and overlap < 2
            and not any(ch.isdigit() for ch in quote)
            and not (task == "risk" and theme != "Cited passage")
        ):
            return False
        return True

    def take(chunk: Chunk) -> None:
        for quote in sentences(chunk.text):
            overlap = len(set(tokenize(quote)) & qtoks)
            theme = _theme(task, quote)
            if not usable(quote, overlap, theme):
                continue
            chosen.append(
                {"quote": quote, "chunk": chunk, "score": score_of[chunk_index[chunk.id]], "theme": theme}
            )
            return

    chunk_index = {chunks[index].id: index for index in ranked}
    # Growth's third passage is the pipeline/market/outlook set. Later passages share
    # a word like "guidance" or "backlog" with a risk factor and would dilute the memo.
    span = ranked[:3] if task == "growth" else ranked
    for _pass in (0, 1):
        for index in span:
            if len(chosen) >= MEMO:
                break
            take(chunks[index])
    if task in THEMES:
        theme_order = {name: n for n, (name, _) in enumerate(THEMES[task])}

        def sort_key(row: dict) -> tuple:
            lead = 0 if task == "summary" and "revenue" in row["quote"].lower() else 1
            return (theme_order.get(row["theme"], 99), lead, -row["score"])

        chosen.sort(key=sort_key)
    return [
        {
            "theme": row["theme"],
            "quote": row["quote"],
            "citation": {
                "id": row["chunk"].id,
                "company": row["chunk"].company,
                "title": row["chunk"].title,
                "section": row["chunk"].section,
                "source_type": row["chunk"].source_type,
                "file": row["chunk"].file,
            },
        }
        for row in chosen
    ]
