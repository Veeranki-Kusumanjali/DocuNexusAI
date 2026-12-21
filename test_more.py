import test_app
import more

def test_ai_delete_export(monkeypatch):
    c = test_app.client
    doc = test_app.post(b"%PDF-7").json()["id"]
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert c.post("/api/ask", json={"question": "tables"}).status_code == 503
    monkeypatch.setattr(more, "llm", lambda s, u: "Yes [1] [99]")
    assert c.post("/api/ask", json={"question": "tables"}).json()["answer"] == "Yes [1] "
    assert c.get(f"/api/file/{doc}").status_code == 200
    assert "a.pdf" in c.get("/api/export.csv").text
    assert c.delete(f"/api/documents/{doc}").status_code == 200
    assert c.get(f"/api/file/{doc}").status_code == 404
