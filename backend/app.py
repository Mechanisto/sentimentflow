"""
SentimentFlow Backend API (FastAPI + SQLite/PostgreSQL + Prometheus).
Menangani input ulasan tunggal, unggah CSV, penyimpanan riwayat, statistik,
dan instrumentasi metrik untuk Prometheus + Grafana.
"""

import csv
import io
import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from database import ReviewAnalysis, get_db, init_db
from preprocess import clean_text

INFERENCE_URL = os.getenv("INFERENCE_URL", "http://inference-service:8001").rstrip("/")
REQUEST_TIMEOUT = float(os.getenv("INFERENCE_TIMEOUT_SECONDS", "30.0"))

# Prometheus Metrics
BACKEND_REQUESTS = Counter(
    "backend_http_requests_total",
    "Total HTTP request pada Backend API",
    ["endpoint", "status"],
)
BACKEND_LATENCY = Histogram(
    "backend_request_latency_seconds",
    "Latensi end-to-end Backend API (p50/p95/p99)",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
BACKEND_PREDICTIONS = Counter(
    "backend_predictions_total",
    "Jumlah hasil analisis sentimen yang tersimpan per kelas",
    ["sentiment", "category"],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="SentimentFlow Backend API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    category: Optional[str] = Field(default="Auto")


class ReviewRecordOut(BaseModel):
    id: int
    original_text: str
    cleaned_text: str
    sentiment: str
    score: float
    category: str
    model_variant: str
    inference_time_ms: float
    created_at: str


def to_record_out(row: ReviewAnalysis) -> ReviewRecordOut:
    return ReviewRecordOut(
        id=row.id,
        original_text=row.original_text,
        cleaned_text=row.cleaned_text,
        sentiment=row.sentiment,
        score=row.score,
        category=row.category,
        model_variant=row.model_variant,
        inference_time_ms=row.inference_time_ms,
        created_at=row.created_at.isoformat() if row.created_at else "",
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready(db: Session = Depends(get_db)):
    try:
        db.query(func.count(ReviewAnalysis.id)).scalar()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database belum siap: {exc}") from exc
    return {"status": "ready"}


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/api/analyze", response_model=ReviewRecordOut)
async def analyze_single(payload: AnalyzeRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    cleaned = clean_text(payload.text)
    if not cleaned:
        BACKEND_REQUESTS.labels(endpoint="/api/analyze", status="400").inc()
        raise HTTPException(status_code=400, detail="Ulasan tidak mengandung teks valid")

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.post(
                f"{INFERENCE_URL}/predict",
                json={"text": cleaned, "category": payload.category},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        BACKEND_REQUESTS.labels(endpoint="/api/analyze", status="502").inc()
        raise HTTPException(status_code=502, detail=f"Gagal menghubungi AI Inference Service: {exc}") from exc

    pred = data["results"][0]
    record = ReviewAnalysis(
        original_text=payload.text.strip(),
        cleaned_text=cleaned,
        sentiment=pred["sentiment"],
        score=float(pred["score"]),
        category=pred["category"],
        model_variant=data["model_variant"],
        inference_time_ms=float(data["inference_time_ms"]),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    elapsed = time.perf_counter() - t0
    BACKEND_LATENCY.labels(endpoint="/api/analyze").observe(elapsed)
    BACKEND_REQUESTS.labels(endpoint="/api/analyze", status="200").inc()
    BACKEND_PREDICTIONS.labels(sentiment=record.sentiment, category=record.category).inc()
    return to_record_out(record)


@app.post("/api/analyze/csv")
async def analyze_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        BACKEND_REQUESTS.labels(endpoint="/api/analyze/csv", status="400").inc()
        raise HTTPException(status_code=400, detail="File harus berformat .csv")

    raw_bytes = await file.read()
    try:
        content = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw_bytes.decode("latin-1")

    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="File CSV kosong atau tidak memiliki header")

    # Deteksi kolom teks (text / ulasan / review) dan kategori opsional
    lower_fields = {f.strip().lower(): f for f in reader.fieldnames}
    text_col = next((lower_fields[k] for k in ("text", "ulasan", "review", "komentar") if k in lower_fields), None)
    cat_col = next((lower_fields[k] for k in ("category", "kategori") if k in lower_fields), None)

    if not text_col:
        raise HTTPException(
            status_code=400,
            detail="CSV wajib memiliki salah satu kolom: 'text', 'ulasan', 'review', atau 'komentar'",
        )

    originals, cleaned_list, categories = [], [], []
    for row in reader:
        raw_text = (row.get(text_col) or "").strip()
        cleaned = clean_text(raw_text)
        if cleaned:
            originals.append(raw_text)
            cleaned_list.append(cleaned)
            categories.append((row.get(cat_col) or "Auto").strip() if cat_col else "Auto")

    if not cleaned_list:
        raise HTTPException(status_code=400, detail="Tidak ada ulasan valid di dalam file CSV")

    try:
        async with httpx.AsyncClient(timeout=max(REQUEST_TIMEOUT, 60.0)) as client:
            resp = await client.post(f"{INFERENCE_URL}/predict", json={"texts": cleaned_list})
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        BACKEND_REQUESTS.labels(endpoint="/api/analyze/csv", status="502").inc()
        raise HTTPException(status_code=502, detail=f"Gagal menghubungi AI Inference Service: {exc}") from exc

    per_item_ms = float(data["inference_time_ms"]) / max(len(cleaned_list), 1)
    saved: List[ReviewRecordOut] = []
    for orig, cln, user_cat, pred in zip(originals, cleaned_list, categories, data["results"]):
        final_cat = user_cat if user_cat and user_cat.lower() != "auto" else pred["category"]
        rec = ReviewAnalysis(
            original_text=orig,
            cleaned_text=cln,
            sentiment=pred["sentiment"],
            score=float(pred["score"]),
            category=final_cat,
            model_variant=data["model_variant"],
            inference_time_ms=round(per_item_ms, 2),
        )
        db.add(rec)
        db.flush()
        BACKEND_PREDICTIONS.labels(sentiment=rec.sentiment, category=rec.category).inc()
        saved.append(to_record_out(rec))

    db.commit()
    elapsed = time.perf_counter() - t0
    BACKEND_LATENCY.labels(endpoint="/api/analyze/csv").observe(elapsed)
    BACKEND_REQUESTS.labels(endpoint="/api/analyze/csv", status="200").inc()

    return {
        "processed": len(saved),
        "model_variant": data["model_variant"],
        "total_inference_time_ms": data["inference_time_ms"],
        "items": saved,
    }


@app.get("/api/history", response_model=List[ReviewRecordOut])
def get_history(
    sentiment: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    q = db.query(ReviewAnalysis)
    if sentiment and sentiment.lower() != "all":
        q = q.filter(ReviewAnalysis.sentiment == sentiment.lower())
    if category and category.lower() != "all":
        q = q.filter(ReviewAnalysis.category == category)
    rows = q.order_by(ReviewAnalysis.created_at.desc()).limit(limit).all()
    return [to_record_out(r) for r in rows]


@app.get("/api/stats")
def get_stats(db: Session = Depends(get_db)):
    total = db.query(func.count(ReviewAnalysis.id)).scalar() or 0
    avg_latency = db.query(func.avg(ReviewAnalysis.inference_time_ms)).scalar() or 0.0

    sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
    for sent, cnt in (
        db.query(ReviewAnalysis.sentiment, func.count(ReviewAnalysis.id))
        .group_by(ReviewAnalysis.sentiment)
        .all()
    ):
        sentiment_counts[sent] = cnt

    category_breakdown = {}
    for cat, sent, cnt in (
        db.query(ReviewAnalysis.category, ReviewAnalysis.sentiment, func.count(ReviewAnalysis.id))
        .group_by(ReviewAnalysis.category, ReviewAnalysis.sentiment)
        .all()
    ):
        category_breakdown.setdefault(cat, {"positive": 0, "neutral": 0, "negative": 0})
        category_breakdown[cat][sent] = cnt

    return {
        "total_reviews": total,
        "avg_inference_time_ms": round(float(avg_latency), 2),
        "sentiment_distribution": sentiment_counts,
        "category_distribution": category_breakdown,
    }
