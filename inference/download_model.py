"""
Init Container script untuk mengunduh model pretrained IndoBERT dari Hugging Face
(default: taufiqdp/indonesian-sentiment) ke shared volume (/models/indobert_pretrained)
sebelum AI Inference Service mulai melayani request.
"""

import json
import os
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    hf_model_name = os.getenv("HF_MODEL_NAME", "taufiqdp/indonesian-sentiment").strip()
    model_dir = Path(os.getenv("MODEL_DIR", "/models"))
    target_dir = model_dir / "indobert_pretrained"
    target_dir.mkdir(parents=True, exist_ok=True)

    config_file = target_dir / "config.json"
    if config_file.exists():
        print(f"[INIT] Model pretrained sudah tersedia di {target_dir}, melewati unduhan.")
        return

    print(f"[INIT] Mengunduh model pretrained '{hf_model_name}' dari Hugging Face ke {target_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(hf_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(hf_model_name)

    tokenizer.save_pretrained(target_dir)
    model.save_pretrained(target_dir)

    manifest = {
        "source": "huggingface_pretrained",
        "hf_model_name": hf_model_name,
        "saved_to": str(target_dir),
    }
    (target_dir / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"[INIT] Model pretrained '{hf_model_name}' berhasil disimpan ke {target_dir}")


if __name__ == "__main__":
    main()
