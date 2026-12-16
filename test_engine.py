"""One check for fusion, PDF text, company filtering, and citation integrity."""

from pathlib import Path

import shutil

from engine import BM25, Index, ROOT, clean_company, ingest_files, load_chunks, read_text, rrf, tokenize
from server import parse_multipart

CORPUS = ROOT / "corpus"
LENDER = "What happens if cash gets tight and lenders must be paid?"


def test_rank_math():
    fused = rrf([[0, 1, 2], [0, 2, 1]], 3)
    assert fused[0] > fused[1] and fused[0] > fused[2]
    bm25 = BM25([tokenize("GridCo accounted for revenue"), tokenize("Medicare payment rates")])
    scores = bm25.scores(tokenize("GridCo revenue"))
    assert scores[0] > scores[1]


def test_pdf_text():
    text = "Revolver covenant sample for extraction."
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 50 750 Td ({escaped}) Tj ET".encode()
    objects = []

    def obj(body: bytes) -> bytes:
        return f"{len(objects) + 1} 0 obj\n".encode() + body + b"\nendobj\n"

    objects.append(obj(b"<< /Type /Catalog /Pages 2 0 R >>"))
    objects.append(obj(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"))
    objects.append(
        obj(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        )
    )
    objects.append(obj(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"))
    objects.append(obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"))
    header = b"%PDF-1.4\n"
    body = b"".join(objects)
    offsets, pos = [], len(header)
    for part in objects:
        offsets.append(pos)
        pos += len(part)
    xref = b"xref\n0 6\n0000000000 65535 f \n" + b"".join(
        f"{off:010d} 00000 n \n".encode() for off in offsets
    )
    trailer = f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{len(header) + len(body)}\n%%EOF\n".encode()
    path = ROOT / "_test.pdf"
    path.write_bytes(header + body + xref + trailer)
    try:
        assert "Revolver covenant" in read_text(path)
    finally:
        path.unlink(missing_ok=True)


def _trace(result) -> str:
    lines = []
    for row in result["trace"]:
        lines.append(
            f"bm25={row['bm25_rank']} emb={row['dense_rank']} "
            f"fuse={row['fusion_rank']} rr={row['rerank_rank']} {row['section']}"
        )
    lines.append(" | ".join(item["quote"][:80] for item in result["items"]))
    return "\n".join(lines)


def test_corpus(index: Index):
    companies = {chunk.company for chunk in index.chunks}
    assert {"HelioGrid", "Meridian Health"} <= companies
    assert {chunk.source_type for chunk in index.chunks} == {
        "filing",
        "financials",
        "presentation",
        "market",
    }
    customers = index.analyze("HelioGrid", "ask", "Which customers dominate revenue?")
    blob = " ".join(item["quote"] for item in customers["items"])
    assert "GridCo" in blob, _trace(customers)
    assert "Medicare" not in blob
    for item in customers["items"]:
        chunk = index.by_id[item["citation"]["id"]]
        assert item["quote"] in chunk.text
        assert chunk.company == "HelioGrid"

    lender = index.analyze("HelioGrid", "ask", LENDER)
    debt = [row for row in lender["trace"] if "revolving facility" in row["text"]]
    assert debt, _trace(lender)
    best = min(debt, key=lambda row: row["dense_rank"])
    assert best["dense_rank"] < best["bm25_rank"], _trace(lender)
    quoted = " ".join(item["quote"] for item in lender["items"]).lower()
    assert "revolving" in quoted or "coverage" in quoted, _trace(lender)
    for item in lender["items"]:
        assert item["quote"] in index.by_id[item["citation"]["id"]].text

    market = index.analyze("Meridian Health", "ask", "How large is the addressable market?")
    market_blob = " ".join(item["quote"] for item in market["items"])
    assert "$64 billion" in market_blob, _trace(market)
    assert "$18 billion" not in market_blob

    summary = index.analyze(
        "HelioGrid",
        "summary",
        "What were revenue, margins, operating income, cash, and the outlook?",
    )
    kinds = {item["citation"]["source_type"] for item in summary["items"]}
    assert len(summary["items"]) >= 3 and len(kinds) >= 3, _trace(summary)
    growth = index.analyze(
        "HelioGrid",
        "growth",
        "What expansion, new markets, contracts, guidance, and market size does the company describe?",
    )
    growth_blob = " ".join(item["quote"] for item in growth["items"])
    assert "$18 billion" in growth_blob and ("$210 million" in growth_blob or "ERCOT" in growth_blob), _trace(growth)
    assert "class action" not in growth_blob.lower()


def test_upload_is_searchable():
    root = ROOT / "_upload_test"
    shutil.rmtree(root, ignore_errors=True)
    body = (
        b"------test\r\n"
        b'Content-Disposition: form-data; name="company"\r\n\r\n'
        b"Pinetree Foods\r\n"
        b"------test\r\n"
        b'Content-Disposition: form-data; name="kind"\r\n\r\n'
        b"filing\r\n"
        b"------test\r\n"
        b'Content-Disposition: form-data; name="files"; filename="notes.md"\r\n'
        b"Content-Type: text/markdown\r\n\r\n"
        b"# Notes\n\n## Customers\n\nPinetree Foods sells most of its revenue to Harbor Market under a contract that renews in March 2027.\n"
        b"\r\n------test\r\n"
        b'Content-Disposition: form-data; name="files"; filename="liquidity.md"\r\n\r\n'
        b"# Liquidity\n\n## Facility\n\nThe Pinetree revolving credit line is $40 million, with $11 million drawn at year end.\n"
        b"\r\n------test--\r\n"
    )
    fields, files = parse_multipart(body, "multipart/form-data; boundary=----test")
    assert len(files) == 2
    saved = ingest_files(root, fields["company"], fields["kind"], files)
    assert len(saved) == 2 and all(name.startswith("filing__") for name in saved)
    blob = " ".join(chunk.text for chunk in load_chunks(root))
    assert "Harbor Market" in blob and "$40 million" in blob
    named = ingest_files(
        root, "Pinetree Foods", "other", [("a.md", b"# A\n\n## One\n\nNamed file text.\n")], "Harbor notes.txt"
    )
    assert named == ["Harbor notes.txt"]
    paired = ingest_files(
        root,
        "Pinetree Foods",
        "other",
        [("a.md", b"# A\n\n## One\n\nFirst.\n"), ("b.md", b"# B\n\n## Two\n\nSecond.\n")],
        "Board pack",
    )
    assert paired == ["Board pack__a.md", "Board pack__b.md"]
    try:
        ingest_files(root, "Pinetree Foods", "other", [("a.md", b"x")], "  ")
    except ValueError:
        pass
    else:
        raise AssertionError("blank other name was accepted")
    try:
        clean_company("../etc")
    except ValueError:
        pass
    else:
        raise AssertionError("company path was accepted")
    shutil.rmtree(root)


if __name__ == "__main__":
    test_rank_math()
    test_pdf_text()
    test_upload_is_searchable()
    # load_chunks is cheap; Index.load downloads models on first run.
    assert len(load_chunks(CORPUS)) > 10
    index = Index.load(CORPUS)
    test_corpus(index)
    print(f"ok {len(index.chunks)} passages")
