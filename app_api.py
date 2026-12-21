"""DocuNexus AI, phase 1: upload, deduplicate, parse, index and search PDFs."""
import hashlib, os, sqlite3, threading, uuid
from functools import lru_cache
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from qdrant_client import QdrantClient, models

ROOT = Path(os.getenv("DOCUNEXUS_HOME", "platform_data"))
(ROOT / "files").mkdir(parents=True, exist_ok=True)
MAX_BYTES = 20 * 1024 * 1024
lock = threading.Lock()  # one writer at a time; local Qdrant is single-process
app = FastAPI(title="DocuNexus AI")

def db():
    con = sqlite3.connect(ROOT / "meta.db")
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS documents(
        id TEXT PRIMARY KEY, name TEXT, size INTEGER, chunks INTEGER DEFAULT 0,
        status TEXT, error TEXT, uploaded TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return con

def run(sql, args=()):
    con = db()
    with con:
        rows = [dict(r) for r in con.execute(sql, args)]
    con.close()
    return rows

@lru_cache
def vectors():
    client = QdrantClient(path=str(ROOT / "qdrant"))
    if not client.collection_exists("chunks"):
        client.create_collection("chunks", vectors_config=models.VectorParams(
            size=384, distance=models.Distance.COSINE))
    return client

@lru_cache
def model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed(texts):
    return model().encode(texts).tolist()

@lru_cache
def parser():
    from docling.chunking import HybridChunker
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    options = PdfPipelineOptions()
    options.do_ocr = False  # scanned PDFs are not supported yet
    converter = DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    return converter, HybridChunker()

def parse(path):
    converter, chunker = parser()
    out = []
    for c in chunker.chunk(dl_doc=converter.convert(path).document):
        pages = sorted({p.page_no for item in c.meta.doc_items for p in item.prov})
        out.append({"text": chunker.contextualize(chunk=c), "pages": pages})
    return out

@app.post("/api/documents", status_code=201)
def upload(file: UploadFile):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 20 MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(415, "Only PDF files are accepted")
    doc_id = hashlib.sha256(data).hexdigest()
    name = Path(file.filename or "document.pdf").name
    with lock:
        old = run("SELECT name, status FROM documents WHERE id=?", (doc_id,))
        if old and old[0]["status"] == "ready":
            raise HTTPException(409, f"Duplicate of {old[0]['name']}")
        path = ROOT / "files" / f"{doc_id}.pdf"
        path.write_bytes(data)
        run("INSERT OR REPLACE INTO documents(id,name,size,status) VALUES(?,?,?,?)",
            (doc_id, name, len(data), "processing"))
        try:
            chunks = parse(path)
            if not chunks:
                raise ValueError("No text found (is it a scanned PDF?)")
            vecs = embed([c["text"] for c in chunks])
            vectors().upsert("chunks", points=[models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{i}")),  # stable on retry
                vector=v, payload={**c, "doc_id": doc_id, "name": name, "order": i})
                for i, (c, v) in enumerate(zip(chunks, vecs))])
        except Exception as e:
            run("UPDATE documents SET status='failed', error=? WHERE id=?",
                (str(e)[:300], doc_id))
            raise HTTPException(422, f"Processing failed: {str(e)[:200]}")
        run("UPDATE documents SET status='ready', chunks=? WHERE id=?",
            (len(chunks), doc_id))
    return {"id": doc_id, "name": name, "chunks": len(chunks)}

@app.get("/api/documents")
def documents():
    return run("SELECT * FROM documents ORDER BY uploaded DESC")

@app.get("/api/search")
def search(q: str, k: int = 5):
    if not q.strip() or not 1 <= k <= 20:
        raise HTTPException(422, "Enter a question; k must be 1 to 20")
    vec = embed([q])[0]
    with lock:
        hits = vectors().query_points("chunks", query=vec, limit=k).points
    return [{**h.payload, "score": h.score} for h in hits]

@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
