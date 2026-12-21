import json
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

with open("chunks.json", encoding="utf-8") as f:
    records = json.load(f)

client = QdrantClient(path="qdrant_data")

if client.collection_exists("docs"):
    client.delete_collection("docs")
client.create_collection(
    "docs",
    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))

vectors = model.encode([r["text"] for r in records])
client.upsert("docs", points=[
    models.PointStruct(id=i, payload=r, vector=v.tolist())
    for i, (r, v) in enumerate(zip(records, vectors))])

while True:
    question = input("\nAsk (or type exit): ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue
    hits = client.query_points(
        "docs", query=model.encode(question).tolist(), limit=3).points
    for hit in hits:
        print(f"\n[{hit.score:.2f}] {hit.payload['source']}")
        print(hit.payload["text"][:400])

client.close()
