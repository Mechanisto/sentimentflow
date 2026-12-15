"""
Evaluasi & Pencatatan MLOps (Tanpa Training):
Menggunakan model IndoBERT pretrained yang sudah di-fine-tune pada sentimen Indonesia
(default: taufiqdp/indonesian-sentiment dari Hugging Face).
- Mengevaluasi performa pada split test resmi IndoNLU SmSA.
- Menghitung Accuracy, Precision, Recall, Macro F1, Confusion Matrix, Latency p50/p95/p99, dan RAM (RSS).
- Mencatat seluruh parameter, metrik, dan artefak ke MLflow Tracking & Model Registry.
"""

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["negative", "neutral", "positive"]


def load_params(params_path: str) -> dict:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_hf_label(raw_label: str) -> str:
    lower = str(raw_label).strip().lower()
    if "pos" in lower or lower == "label_0":
        return "positive"
    if "neg" in lower or lower == "label_2":
        return "negative"
    return "neutral"


def save_confusion_matrix(y_true, y_pred, out_path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=LABELS,
        yticklabels=LABELS,
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


@torch.no_grad()
def predict_dataset(
    texts: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
    max_length: int = 128,
    batch_size: int = 32,
) -> list[str]:
    id2label = getattr(model.config, "id2label", {0: "positive", 1: "neutral", 2: "negative"})
    preds: list[str] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model(**encoded).logits
        pred_ids = torch.argmax(logits, dim=-1).cpu().numpy()
        for idx in pred_ids:
            preds.append(normalize_hf_label(id2label.get(int(idx), "neutral")))
    return preds


@torch.no_grad()
def measure_inference_latency(
    texts: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
    max_length: int,
    n_samples: int = 50,
) -> dict:
    sample = texts[: min(n_samples, len(texts))]
    latencies_ms = []
    for text in sample:
        t0 = time.perf_counter()
        encoded = tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        _ = model(**encoded).logits
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies_ms)
    return {
        "inference_mean_ms": float(np.mean(arr)),
        "inference_p50_ms": float(np.percentile(arr, 50)),
        "inference_p95_ms": float(np.percentile(arr, 95)),
        "inference_p99_ms": float(np.percentile(arr, 99)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi IndoBERT Pretrained (tanpa training) + MLflow")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--params", type=str, default="params.yaml")
    parser.add_argument("--output-dir", type=str, default="models/indobert_pretrained")
    parser.add_argument(
        "--mlflow-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
    )
    args = parser.parse_args()

    cfg = load_params(args.params)["indobert_pretrained"]
    model_name = cfg["hf_model_name"]
    max_length = int(cfg["max_length"])
    batch_size = int(cfg["batch_size"])
    max_eval_samples = cfg.get("max_eval_samples")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(data_dir / "test.csv")
    if max_eval_samples:
        test_df = test_df.head(int(max_eval_samples))

    texts = test_df["clean_text"].tolist()
    y_true = test_df["label"].tolist()

    print(f"[INFO] Memuat model pretrained Hugging Face (CPU-only): {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()

    print(f"[INFO] Mengevaluasi {len(texts)} ulasan pada split test SmSA...")
    y_pred = predict_dataset(texts, tokenizer, model, max_length=max_length, batch_size=batch_size)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    latency_stats = measure_inference_latency(texts, tokenizer, model, max_length=max_length)
    mem_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

    metrics = {
        "test_accuracy": float(acc),
        "test_precision_macro": float(prec),
        "test_recall_macro": float(rec),
        "test_macro_f1": float(macro_f1),
        "eval_samples": int(len(texts)),
        "process_rss_mb": float(mem_mb),
        **latency_stats,
    }

    cm_path = out_dir / "confusion_matrix.png"
    save_confusion_matrix(y_true, y_pred, cm_path, f"Confusion Matrix — {model_name}")

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    metadata = {
        "model_variant": "indobert_pretrained",
        "hf_model_name": model_name,
        "training_performed": False,
        "max_length": max_length,
        "id2label": getattr(model.config, "id2label", {}),
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report_txt = classification_report(y_true, y_pred, labels=LABELS, digits=4)
    (out_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")

    print("\n=== Classification Report (Test SmSA) ===")
    print(report_txt)
    print(f"[OK] Macro F1 = {macro_f1:.4f} | p95 latency = {latency_stats['inference_p95_ms']:.2f} ms | RSS = {mem_mb:.1f} MB")

    # Catat ke MLflow (tidak menggagalkan evaluasi jika MLflow server belum aktif)
    try:
        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment("sentimentflow-pretrained-eval")
        with mlflow.start_run(run_name="eval-indobert-pretrained"):
            mlflow.log_params(
                {
                    "hf_model_name": model_name,
                    "training_performed": False,
                    "max_length": max_length,
                    "batch_size": batch_size,
                    "eval_samples": len(texts),
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(cm_path), artifact_path="evaluation")
            mlflow.log_artifact(str(metrics_path), artifact_path="evaluation")
            mlflow.log_artifact(str(meta_path), artifact_path="model_metadata")
            mlflow.log_artifact(str(out_dir / "classification_report.txt"), artifact_path="evaluation")
        print(f"[OK] Hasil evaluasi & artefak berhasil dicatat ke MLflow ({args.mlflow_uri})")
    except Exception as exc:
        print(f"[WARN] MLflow tidak terjangkau ({exc}); hasil lokal tetap tersimpan di {out_dir}")


if __name__ == "__main__":
    main()
