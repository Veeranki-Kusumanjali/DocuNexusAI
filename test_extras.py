import test_app  # sets the temporary data folder and stand-in models
import extras

def test_features():
    c = test_app.client
    test_app.post(b"%PDF-9")
    assert c.get("/api/find?q=tables&mode=hybrid").json()
    groups = c.get("/api/organize").json()
    doc = next(iter(groups.values()))[0]["id"]
    c.put("/api/category", json={"doc_id": doc, "category": "Manual"})
    assert "Manual" in c.get("/api/organize").json()
    assert c.get("/api/quality").json()["total_chunks"] >= 1
    assert c.get(f"/api/chunks/{doc}").json()
    r = c.post("/api/evaluate", json=[{"question": "tables", "keyword": "tables"}]).json()
    assert r["hybrid"]["hit@3"] == 1
    assert c.get("/studio").status_code == 200
