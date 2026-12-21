import json
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

tests = [
    ("How does Docling handle tables?", "TableFormer"),
    ("Which OCR engine does Docling use?", "EasyOCR"),
    ("Which license is Docling released under?", "MIT"),
    ("Which dataset was the layout model trained on?", "DocLayNet"),
    ("Which output formats does Docling support?", "JSON"),
]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
with open("chunks.json", encoding="utf-8") as f:
    records = json.load(f)

client = QdrantClient(":memory:")
client.create_collection("docs", vectors_config=models.VectorParams(
    size=384, distance=models.Distance.COSINE))
client.upsert("docs", points=[
    models.PointStruct(id=i, payload=r, vector=model.encode(r["text"]).tolist())
    for i, r in enumerate(records)])

found = 0
for question, keyword in tests:
    hits = client.query_points(
        "docs", query=model.encode(question).tolist(), limit=3).points
    ok = any(keyword in h.payload["text"] for h in hits)
    found += ok
    print("PASS" if ok else "FAIL", question)

print(f"Hit rate@3: {found}/{len(tests)}")
