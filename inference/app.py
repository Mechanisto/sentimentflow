"""
SentimentFlow AI Inference Service (FastAPI + PyTorch CPU + Hugging Face Pretrained + Prometheus).
Menggunakan model IndoBERT pretrained yang sudah di-fine-tune untuk sentimen bahasa Indonesia
(default: taufiqdp/indonesian-sentiment) tanpa perlu training ulang.
Endpoint: /predict, /health (liveness), /ready (readiness), /metrics (Prometheus).
"""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Konfigurasi dari Environment / ConfigMap
MODEL_VARIANT = os.getenv("MODEL_VARIANT", "indobert_pretrained").strip().lower()
HF_MODEL_NAME = os.getenv("HF_MODEL_NAME", "taufiqdp/indonesian-sentiment").strip()
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "128"))

# Prometheus Metrics
INFERENCE_REQUESTS = Counter(
    "inference_requests_total",
    "Total request ke endpoint /predict",
    ["model_variant", "status"],
)
INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds",
    "Distribusi latensi inferensi per request (untuk p50/p95/p99)",
    ["model_variant"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
INFERENCE_PREDICTIONS = Counter(
    "inference_predictions_total",
    "Jumlah prediksi per kelas sentimen",
    ["model_variant", "sentiment"],
)
MODEL_LOADED_GAUGE = Gauge(
    "inference_model_loaded",
    "1 jika model sudah termuat dan siap melayani, 0 jika belum",
    ["model_variant"],
)

# Kategori sederhana berbasis kata kunci untuk ringkasan bisnis di dashboard
CATEGORY_KEYWORDS = {
    "Pengiriman": ["kirim", "kurir", "paket", "packing", "kemasan", "sampai", "lama", "cepat", "ekspedisi"],
    "Kualitas Produk": ["bagus", "rusak", "cacat", "bahan", "kualitas", "ori", "asli", "awet", "pecah", "sesuai"],
    "Pelayanan": ["admin", "penjual", "seller", "ramah", "respon", "cs", "layanan", "pelayanan", "balas"],
    "Harga": ["harga", "murah", "mahal", "diskon", "worth", "promo", "ongkir", "biaya"],
}


def detect_category(text: str, user_category: Optional[str] = None) -> str:
    if user_category and user_category.strip() and user_category.strip().lower() != "auto":
        return user_category.strip()
    lower = text.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return category
    return "Umum"


def normalize_label(raw_label: str) -> str:
    lower = str(raw_label).strip().lower()
    if "pos" in lower or lower == "label_0":
        return "positive"
    if "neg" in lower or lower == "label_2":
        return "negative"
    return "neutral"


class ModelHolder:
    """Memuat model IndoBERT pretrained dari cache lokal (/models) atau langsung dari Hugging Face."""

    def __init__(self) -> None:
        self.ready: bool = False
        self.variant: str = MODEL_VARIANT
        self.mode: str = "uninitialized"
        self.tokenizer = None
        self.classifier = None

    def load(self) -> None:
        MODEL_LOADED_GAUGE.labels(model_variant=self.variant).set(0)
        local_model_dir = MODEL_DIR / "indobert_pretrained"

        if (local_model_dir / "config.json").exists():
            source = str(local_model_dir)
            self.mode = "indobert_pretrained_local_cache"
        else:
            source = HF_MODEL_NAME
            self.mode = "indobert_pretrained_hf_hub"

        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.classifier = AutoModelForSequenceClassification.from_pretrained(source)
        self.classifier.eval()

        self.ready = True
        MODEL_LOADED_GAUGE.labels(model_variant=self.variant).set(1)

    @torch.no_grad()
    def predict_batch(self, texts: List[str]) -> List[tuple[str, float]]:
        if not self.ready:
            raise RuntimeError("Model belum siap")

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        logits = self.classifier(**encoded).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        id2label = getattr(self.classifier.config, "id2label", {0: "positive", 1: "neutral", 2: "negative"})

        results = []
        for row in probs:
            idx = int(np.argmax(row))
            label = normalize_label(id2label.get(idx, "neutral"))
            results.append((label, float(row[idx])))
        return results


holder = ModelHolder()


@asynccontextmanager
async def lifespan(app: FastAPI):
    holder.load()
    yield


app = FastAPI(title="SentimentFlow AI Inference Service", version="2.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    text: Optional[str] = Field(default=None, description="Satu teks ulasan")
    texts: Optional[List[str]] = Field(default=None, description="Daftar teks ulasan (batch)")
    category: Optional[str] = Field(default=None, description="Kategori opsional")


class PredictionItem(BaseModel):
    text: str
    sentiment: str
    score: float
    category: str


class PredictResponse(BaseModel):
    model_variant: str
    model_mode: str
    inference_time_ms: float
    results: List[PredictionItem]


@app.get("/health")
def health():
    """Liveness probe: memastikan proses FastAPI masih hidup."""
    return {"status": "ok", "model_variant": holder.variant, "hf_model": HF_MODEL_NAME}


@app.get("/ready")
def ready():
    """Readiness probe: HTTP 200 hanya setelah model selesai dimuat."""
    if not holder.ready:
        raise HTTPException(status_code=503, detail="Model masih dimuat")
    return {"status": "ready", "model_variant": holder.variant, "mode": holder.mode, "hf_model": HF_MODEL_NAME}


@app.get("/metrics")
def metrics():
    """Endpoint Prometheus scrape."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not holder.ready:
        INFERENCE_REQUESTS.labels(model_variant=holder.variant, status="503").inc()
        raise HTTPException(status_code=503, detail="Model belum siap")

    input_texts: List[str] = []
    if req.texts:
        input_texts = [t for t in req.texts if isinstance(t, str) and t.strip()]
    elif req.text and req.text.strip():
        input_texts = [req.text.strip()]

    if not input_texts:
        INFERENCE_REQUESTS.labels(model_variant=holder.variant, status="400").inc()
        raise HTTPException(status_code=400, detail="Field 'text' atau 'texts' tidak boleh kosong")

    t0 = time.perf_counter()
    try:
        preds = holder.predict_batch(input_texts)
        elapsed_sec = time.perf_counter() - t0
        INFERENCE_LATENCY.labels(model_variant=holder.variant).observe(elapsed_sec)
        INFERENCE_REQUESTS.labels(model_variant=holder.variant, status="200").inc()

        items: List[PredictionItem] = []
        for text, (sentiment, score) in zip(input_texts, preds):
            INFERENCE_PREDICTIONS.labels(model_variant=holder.variant, sentiment=sentiment).inc()
            items.append(
                PredictionItem(
                    text=text,
                    sentiment=sentiment,
                    score=round(score, 4),
                    category=detect_category(text, req.category),
                )
            )

        return PredictResponse(
            model_variant=holder.variant,
            model_mode=holder.mode,
            inference_time_ms=round(elapsed_sec * 1000.0, 2),
            results=items,
        )
    except Exception as exc:
        INFERENCE_REQUESTS.labels(model_variant=holder.variant, status="500").inc()
        raise HTTPException(status_code=500, detail=f"Kesalahan inferensi: {exc}")
