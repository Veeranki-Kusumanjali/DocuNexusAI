# DocuNexus AI
From unstructured data to organized intelligence.

Turns PDFs into searchable, organized knowledge.

## Features
- PDF upload with exact duplicate detection
- Docling parsing and chunking, Qdrant index
- Keyword, semantic and hybrid search
- Topic grouping, quality report, retrieval evaluation
- Optional AI answers with numbered sources (Groq)

## Flow
PDF -> Docling -> chunks -> MiniLM embeddings -> Qdrant -> search -> Groq (optional)

## Run (Windows)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements-api.txt
    python -m uvicorn more:app --port 8000

Open http://127.0.0.1:8000. For AI answers, set GROQ_API_KEY first.

## Limitations
No login (local use only). Scanned PDFs are not supported.
AI answers send retrieved passages to Groq.
'@ | Set-Content -Encoding utf8 README.md
git add README.md
git commit -m "Add project README"
git push
