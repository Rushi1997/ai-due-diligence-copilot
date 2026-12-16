"""Local UI for the due diligence copilot. Binds to 127.0.0.1 only."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from engine import ROOT, Index, clean_company, ingest_files

PORT = 8765
INDEX: Index | None = None
LOCK = threading.Lock()
TASKS = {"summary", "risk", "growth", "ask"}
UPLOAD_LIMIT = 32_000_000


def parse_multipart(body: bytes, content_type: str) -> tuple[dict[str, str], list[tuple[str, bytes]]]:
    match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type or "")
    if not match:
        raise ValueError("Upload the files as a multipart form.")
    boundary = (match.group(1) or match.group(2)).encode()
    fields: dict[str, str] = {}
    files: list[tuple[str, bytes]] = []
    for part in body.split(b"--" + boundary):
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"--"):
            part = part[:-2]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if not part or part == b"--":
            continue
        header, sep, data = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        disposition = header.decode("utf-8", "replace")
        name_match = re.search(r'name="([^"]*)"', disposition)
        file_match = re.search(r'filename="([^"]*)"', disposition)
        if not name_match:
            continue
        if file_match and file_match.group(1):
            files.append((file_match.group(1), data))
        else:
            fields[name_match.group(1)] = data.decode("utf-8", "replace")
    return fields, files


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/library"):
            body = (ROOT / "static" / "index.html").read_bytes()
            self._send(200, body, "text/html; charset=utf-8")
            return
        if path == "/api/meta":
            assert INDEX is not None
            self._send(
                200,
                {
                    "companies": INDEX.companies,
                    "documents": INDEX.documents(),
                    "chunks": len(INDEX.chunks),
                },
            )
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        self._send(404, {"error": "Not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0") or 0)
        limit = UPLOAD_LIMIT if path == "/api/upload" else 100_000
        if length > limit:
            self._send(400, {"error": "Request is too large."})
            return
        raw = self.rfile.read(length) if length else b""
        try:
            if path == "/api/upload":
                self._send(200, self._upload(raw))
                return
            if path != "/api/analyze":
                self._send(404, {"error": "Not found"})
                return
            payload = json.loads(raw or b"{}")
            company = (payload.get("company") or "").strip() or None
            task = payload.get("task") or "ask"
            query = payload.get("query") or ""
            if task not in TASKS:
                raise ValueError(f"Unknown task: {task}")
            assert INDEX is not None
            with LOCK:
                result = INDEX.analyze(company, task, query)
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send(400, {"error": str(exc)})
            return
        except Exception as exc:  # surface model/index failures in the page
            self._send(500, {"error": str(exc)})
            return
        self._send(200, result)

    def _upload(self, raw: bytes) -> dict:
        fields, files = parse_multipart(raw, self.headers.get("Content-Type", ""))
        company = clean_company(fields.get("company", ""))
        assert INDEX is not None
        with LOCK:
            saved = ingest_files(
                ROOT / "corpus",
                company,
                fields.get("kind") or "document",
                files,
                fields.get("other_name", ""),
            )
            INDEX.reindex(ROOT / "corpus")
            chunks = len(INDEX.chunks)
        return {"company": company, "files": saved, "chunks": chunks}

    def _send(self, code: int, body, content_type: str = "application/json; charset=utf-8"):
        if isinstance(body, dict):
            data = json.dumps(body).encode()
        elif isinstance(body, bytes):
            data = body
        else:
            data = str(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args):
        print(f"{self.address_string()} {fmt % args}", flush=True)


def main():
    global INDEX
    print("Indexing filings, financials, presentations, and market reports...", flush=True)
    INDEX = Index.load(ROOT / "corpus")
    httpd = None
    for port in range(PORT, PORT + 10):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            continue
        print(
            f"Ready. {len(INDEX.chunks)} passages, {len(INDEX.companies)} companies. "
            f"http://127.0.0.1:{port}",
            flush=True,
        )
        break
    if httpd is None:
        raise SystemExit(f"No free port from {PORT} to {PORT + 9}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
