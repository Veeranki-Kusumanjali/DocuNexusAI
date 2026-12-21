"""Adds hybrid search, organization, quality checks, chunk view and evaluation."""
import math, re, time
from collections import Counter
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path
import app_api as core
from app_api import app, run, lock

STOP = set("the and for with that this are was from have has not can our their which will into its".split())
words = lambda t: re.findall(r"[a-z0-9]{2,}", t.lower())

def points():
    with lock:
        found, offset = [], None
        while True:
            batch, offset = core.vectors().scroll("chunks", limit=256, offset=offset, with_vectors=True)
            found += batch
            if offset is None:
                return found

def keyword(q, pts):
    """BM25 ranking."""
    docs = [Counter(words(p.payload["text"])) for p in pts]
    avg = sum(sum(d.values()) for d in docs) / max(len(docs), 1)
    scores = [0.0] * len(docs)
    for term in set(words(q)) - STOP:
        df = sum(term in d for d in docs)
        idf = math.log(1 + (len(docs) - df + .5) / (df + .5))
        for i, d in enumerate(docs):
            if d[term]:
                scores[i] += idf * d[term] * 2.5 / (d[term] + 1.5 * (.25 + .75 * sum(d.values()) / avg))
    return [pts[i] for i in sorted(range(len(docs)), key=lambda i: -scores[i]) if scores[i]]

def rank(q, mode, pts):
    kw = keyword(q, pts)
    if mode == "keyword":
        return kw
    v = core.embed([q])[0]
    sem = sorted(pts, key=lambda p: -cos(v, p.vector))
    if mode == "semantic":
        return sem
    score, by_id = Counter(), {}
    for ranking in (kw, sem):  # reciprocal rank fusion
        for n, p in enumerate(ranking, 1):
            score[p.id] += 1 / (60 + n)
            by_id[p.id] = p
    return [by_id[i] for i, _ in score.most_common()]

def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / ((math.hypot(*a) * math.hypot(*b)) or 1)

def doc_vectors(pts):
    groups = {}
    for p in pts:
        groups.setdefault(p.payload["doc_id"], []).append(p)
    return {d: ([sum(c) / len(g) for c in zip(*(p.vector for p in g))], g) for d, g in groups.items()}

@app.get("/api/find")
def find(q: str, mode: str = "hybrid"):
    if mode not in ("keyword", "semantic", "hybrid") or not q.strip():
        raise HTTPException(422, "Bad question or mode")
    return [p.payload for p in rank(q, mode, points())[:5]]

def overrides():
    run("CREATE TABLE IF NOT EXISTS categories(doc_id TEXT PRIMARY KEY, category TEXT)")
    return {r["doc_id"]: r["category"] for r in run("SELECT * FROM categories")}

@app.get("/api/organize")
def organize(threshold: float = .6):
    groups = []
    docs = doc_vectors(points())
    for d, (v, chunks) in sorted(docs.items()):
        g = max(groups, key=lambda g: cos(v, g["v"]), default=None)
        if not g or cos(v, g["v"]) < threshold:
            g = {"v": v, "docs": []}
            groups.append(g)
        g["docs"].append((d, chunks))
    fixed, out = overrides(), {}
    for g in groups:
        top = Counter(w for _, cs in g["docs"] for p in cs for w in words(p.payload["text"])
                      if w not in STOP and len(w) > 3 and not w.isdigit()).most_common(3)
        label = " / ".join(w for w, _ in top) or "uncategorized"
        for d, cs in g["docs"]:
            out.setdefault(fixed.get(d, label), []).append({"id": d, "name": cs[0].payload["name"]})
    return out

class Category(BaseModel):
    doc_id: str
    category: str

@app.put("/api/category")
def set_category(c: Category):
    overrides()
    run("INSERT OR REPLACE INTO categories VALUES(?,?)", (c.doc_id, c.category.strip()[:80]))
    return c

@app.get("/api/quality")
def quality():
    pts = points()
    text = Counter(" ".join(p.payload["text"].split()).lower() for p in pts)
    docs = list(doc_vectors(pts).values())
    near = [[a[1][0].payload["name"], b[1][0].payload["name"], round(cos(a[0], b[0]), 3)]
            for i, a in enumerate(docs) for b in docs[i + 1:] if cos(a[0], b[0]) > .97]
    return {"failed_documents": run("SELECT name, error FROM documents WHERE status='failed'"),
            "short_chunks": sum(len(p.payload["text"]) < 80 for p in pts),
            "duplicate_chunks": sum(n - 1 for n in text.values()),
            "possible_near_duplicates": near, "total_chunks": len(pts)}

@app.get("/api/chunks/{doc_id}")
def chunks(doc_id: str):
    return sorted((p.payload for p in points() if p.payload["doc_id"] == doc_id), key=lambda c: c["order"])

class Test(BaseModel):
    question: str
    keyword: str

@app.post("/api/evaluate")
def evaluate(tests: list[Test]):
    if not tests:
        raise HTTPException(422, "Add at least one test")
    pts, report = points(), {}
    for mode in ("keyword", "semantic", "hybrid"):
        ranks, start = [], time.perf_counter()
        for t in tests:
            top = rank(t.question, mode, pts)[:5]
            ranks.append(next((n for n, p in enumerate(top, 1)
                               if t.keyword.lower() in p.payload["text"].lower()), 0))
        n = len(tests)
        report[mode] = {**{f"hit@{k}": sum(0 < r <= k for r in ranks) / n for k in (1, 3, 5)},
                        "mrr@5": round(sum(1 / r for r in ranks if r) / n, 3),
                        "avg_ms": round((time.perf_counter() - start) * 1000 / n, 1)}
    return report

@app.get("/studio")
def studio():
    return FileResponse(Path(__file__).parent / "static" / "studio.html")
