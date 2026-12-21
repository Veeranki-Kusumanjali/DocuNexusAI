# DocuNexus AI, phase 1
Run (Windows PowerShell, inside E:\doc-pipeline with .venv active):

    pip install -r requirements-api.txt
    pytest test_app.py
    uvicorn app_api:app --port 8000

Open http://localhost:8000 (API docs at /docs).

Data is stored in platform_data/. Add `platform_data/` to .gitignore before committing.
No login yet: run it on your own computer only. Scanned PDFs are not supported.
