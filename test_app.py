"""Tests with a stand-in parser and embedder, so no models are downloaded."""
import os, tempfile
os.environ["DOCUNEXUS_HOME"] = tempfile.mkdtemp()
from fastapi.testclient import TestClient
import app_api

app_api.parse = lambda path: [{"text": "tables", "pages": [1]}]
app_api.embed = lambda texts: [[1.0] * 384 for _ in texts]
client = TestClient(app_api.app)

def post(data):
    return client.post("/api/documents", files={"file": ("a.pdf", data)})

def test_upload_duplicate_search():
    assert post(b"%PDF-1").status_code == 201
    assert post(b"%PDF-1").status_code == 409
    assert client.get("/api/search?q=tables").json()[0]["pages"] == [1]

def test_rejects_non_pdf():
    assert post(b"hello").status_code == 415

def test_failure_is_recorded_and_retry_works():
    good = app_api.parse
    app_api.parse = lambda path: []
    assert post(b"%PDF-2").status_code == 422
    app_api.parse = good
    assert post(b"%PDF-2").status_code == 201
