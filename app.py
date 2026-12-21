import json
import streamlit as st
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

@st.cache_resource
def load():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    with open("chunks.json", encoding="utf-8") as f:
        records = json.load(f)
    client = QdrantClient(":memory:")
    client.create_collection("docs", vectors_config=models.VectorParams(
        size=384, distance=models.Distance.COSINE))
    client.upsert("docs", points=[
        models.PointStruct(id=i, payload=r,
                           vector=model.encode(r["text"]).tolist())
        for i, r in enumerate(records)])
    return model, client

st.title("Document Search")
model, client = load()
question = st.text_input("Ask a question about the documents")

if question:
    hits = client.query_points(
        "docs", query=model.encode(question).tolist(), limit=3).points
    for hit in hits:
        st.subheader(f"{hit.payload['source']} (score {hit.score:.2f})")
        st.write(hit.payload["text"])
