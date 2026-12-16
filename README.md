# Due Diligence Copilot

Local search over company filings, financial statements, investor presentations, and market reports. The memo quotes retrieved passages and shows the keyword rank, embedding rank, fusion rank, and cross-encoder rank for each one.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python server.py
```

Open the URL the server prints (http://127.0.0.1:8765, or the next free port). The first launch downloads two small models.

On the page, name a company and upload one or more PDF, Markdown, or text files. They are indexed immediately and included in the next search. You can also drop files under `corpus/<company>/` and restart.

```bash
.venv/bin/python test_engine.py
```
