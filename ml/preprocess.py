"""
Preprocessing dataset IndoNLU (SmSA) untuk SentimentFlow.
Mengunduh split resmi train/valid/test SmSA, melakukan normalisasi teks,
dan menyimpan dataset terproses agar dapat dilacak oleh DVC.
"""

import argparse
import os
import re
import unicodedata
from pathlib import Path
from typing import Dict

import pandas as pd
import requests

SMSA_RAW_URLS: Dict[str, str] = {
    "train": "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/train_preprocess.tsv",
    "val": "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/valid_preprocess.tsv",
    "test": "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/test_preprocess.tsv",
}

VALID_LABELS = {"positive", "neutral", "negative"}

LABEL_NORMALIZATION = {
    "positive": "positive",
    "pos": "positive",
    "0": "positive",
    "neutral": "neutral",
    "neu": "neutral",
    "1": "neutral",
    "negative": "negative",
    "neg": "negative",
    "2": "negative",
}


def clean_text(text: str) -> str:
    """Normalisasi teks ulasan bahasa Indonesia (konsisten dengan backend)."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower().strip()
    # Hapus URL, mention, hashtag symbol
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#", "", text)
    # Pertahankan huruf, angka, dan tanda baca dasar
    text = re.sub(r"[^a-z0-9\s.,!?'-]", " ", text)
    # Normalisasi pengulangan spasi
    text = re.sub(r"\s+", " ", text).strip()
    return text


def download_smsa_tsv(raw_dir: Path) -> Dict[str, Path]:
    """Mengunduh file TSV resmi IndoNLU SmSA ke direktori data/raw."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for split, url in SMSA_RAW_URLS.items():
        out_path = raw_dir / f"{split}_preprocess.tsv"
        if not out_path.exists():
            print(f"[INFO] Mengunduh SmSA split '{split}' dari {url} ...")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
        else:
            print(f"[INFO] File sudah ada: {out_path}")
        paths[split] = out_path
    return paths


def load_tsv_split(tsv_path: Path) -> pd.DataFrame:
    """Membaca TSV SmSA (kolom teks dan label dipisahkan tab)."""
    df = pd.read_csv(
        tsv_path,
        sep="\t",
        header=None,
        names=["text", "label"],
        quoting=3,
        on_bad_lines="skip",
    )
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = (
        df["label"].astype(str).str.strip().str.lower().map(LABEL_NORMALIZATION)
    )
    df = df[df["label"].isin(VALID_LABELS)].copy()
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].drop_duplicates(subset=["clean_text"])
    df["word_count"] = df["clean_text"].str.split().str.len()
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess IndoNLU SmSA dataset")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    tsv_paths = download_smsa_tsv(raw_dir)

    summary = {}
    for split, path in tsv_paths.items():
        df = load_tsv_split(path)
        out_csv = processed_dir / f"{split}.csv"
        df.to_csv(out_csv, index=False)
        dist = df["label"].value_counts().to_dict()
        summary[split] = {"rows": len(df), "distribution": dist}
        print(f"[OK] {split}: {len(df)} baris disimpan ke {out_csv} | dist={dist}")

    print("[DONE] Preprocessing selesai.")


if __name__ == "__main__":
    main()
