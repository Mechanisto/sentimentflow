"""
Benchmark Resource Management untuk IndoBERT Pretrained (taufiqdp/indonesian-sentiment):
Mengukur kebutuhan memori (RSS), waktu inferensi (p50/p95/p99), dan pengaruh
panjang teks (pendek / sedang / panjang) serta ukuran batch pada CPU.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TEXT_SAMPLES = {
    "pendek": "Barangnya bagus banget, pengiriman cepat dan penjual sangat ramah!",
    "sedang": (
        "Saya memesan produk ini minggu lalu dan sampai dengan kondisi rapi. "
        "Kualitas bahan cukup sesuai dengan harga yang ditawarkan, meski bagian "
        "kemasan luar sedikit penyok saat tiba. Secara keseluruhan saya puas "
        "dengan layanan toko ini dan mungkin akan membeli lagi."
    ),
    "panjang": (
        "Pengalaman berbelanja di toko ini cukup campur aduk. Di satu sisi, admin "
        "sangat responsif menjawab pertanyaan terkait spesifikasi produk sebelum "
        "pembelian dan memberikan panduan ukuran yang jelas. Namun, proses pengemasan "
        "membutuhkan waktu tiga hari kerja sebelum akhirnya diserahkan ke kurir, "
        "padahal estimasi pengiriman seharusnya lebih cepat. Ketika paket tiba, "
        "produk utama berfungsi normal tanpa cacat fisik, warna sesuai foto katalog, "
        "dan aksesoris tambahan lengkap semua. Sayangnya buku panduan hanya berbahasa "
        "asing sehingga agak membingungkan di awal. Jika kecepatan kirim diperbaiki "
        "dan panduan bahasa Indonesia disertakan, toko ini layak mendapat nilai sempurna "
        "dari pelanggan e-commerce."
    ),
}


@torch.no_grad()
def benchmark_pretrained(model_name: str, max_length: int = 128, repeats: int = 15) -> list[dict]:
    print(f"[INFO] Memuat model pretrained: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()

    # Warm-up 2x agar pengukuran lebih stabil
    for _ in range(2):
        enc = tokenizer(["Ulasan pemanasan"], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        _ = model(**enc).logits

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    rows = []

    for length_cat, text in TEXT_SAMPLES.items():
        latencies = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            enc = tokenizer([text], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            _ = model(**enc).logits
            latencies.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(latencies)
        rows.append(
            {
                "model": model_name,
                "text_length": length_cat,
                "word_count": len(text.split()),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "rss_mb": round(rss_mb, 2),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark IndoBERT Pretrained (panjang teks & memori)")
    parser.add_argument("--model-name", type=str, default="taufiqdp/indonesian-sentiment")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--out-csv", type=str, default="models/benchmark_pretrained.csv")
    args = parser.parse_args()

    results = benchmark_pretrained(args.model_name, max_length=args.max_length, repeats=args.repeats)
    df = pd.DataFrame(results)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\n[OK] Hasil benchmark disimpan ke {args.out_csv}")


if __name__ == "__main__":
    main()
