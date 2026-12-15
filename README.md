# SentimentFlow — Self-Hosted Indonesian Sentiment Analysis on Kubernetes

Proyek Sistem Operasi & MLOps — Prodi S1 Kecerdasan Artifisial, FMIPA Universitas Negeri Surabaya (UNESA).

Model utama menggunakan **IndoBERT Pretrained (SmSA Fine-Tuned)** langsung dari Hugging Face ([`taufiqdp/indonesian-sentiment`](https://huggingface.co/taufiqdp/indonesian-sentiment)) **tanpa proses training ulang**, sehingga tim fokus pada evaluasi performa, pencatatan MLOps (MLflow + DVC), containerization, Kubernetes, observability, dan eksperimen Sistem Operasi.

## Tim Pengembang

| No | Nama Anggota | NIM | Peran Utama |
|---|---|---|---|
| 1 | Silvia | 25032014006 | AI & MLOps (dataset SmSA, evaluasi IndoBERT pretrained, MLflow, DVC, benchmark panjang teks) |
| 2 | Christofarel Rumana Putra | 25032014007 | Aplikasi, Docker, & Load Test (Frontend, Backend API, DB, Dockerfile, docker-compose, Locust) |
| 3 | Camellia Mardatilla Wirantono | 25032014051 | Kubernetes, Monitoring, & Profiling (Inference Dockerfile, GHCR, K8s/HPA, Prometheus+Grafana, cgroups/CFS/OOM) |

## Arsitektur & Struktur Folder

```text
sentimentflow/
├── ml/                 # Preprocessing IndoNLU SmSA, evaluasi IndoBERT pretrained + MLflow, benchmark panjang teks
├── inference/          # FastAPI AI Inference Service (/predict, /health, /ready, /metrics) + Init Container HF downloader
├── backend/            # FastAPI Backend API, SQLite (PVC) / PostgreSQL, REST & Prometheus /metrics
├── frontend/           # Dashboard Web (Nginx unprivileged + HTML/CSS/JS + Chart.js)
├── k8s/                # Manifest Kubernetes (namespace, ConfigMap, Secret, PVC, Deployments, HPA)
│   ├── scenarios/      # Patch resource Skenario 1 (under-provisioned) vs Skenario 2 (profiled)
│   └── monitoring/     # Helm values kube-prometheus-stack, ServiceMonitor, Grafana dashboard JSON
├── loadtest/           # Locust load test (konkurensi 1/10/50 & panjang teks), sample CSV, inspeksi cgroup v2
├── docs/               # Panduan lengkap tahap pengembangan Hari 1–14
├── docker-compose.yml  # Menjalankan seluruh stack lokal
├── Makefile            # Otomatisasi evaluasi -> build -> push GHCR -> deploy -> verify
├── dvc.yaml            # Pipeline DVC versioning data & hasil evaluasi
└── params.yaml         # Konfigurasi evaluasi IndoBERT pretrained
```

## Quick Start (Lokal dengan Docker Compose)

1. Salin konfigurasi environment:
   ```bash
   cp .env.example .env
   ```
2. Jalankan seluruh layanan secara lokal (otomatis mengunduh `taufiqdp/indonesian-sentiment` dari Hugging Face):
   ```bash
   docker compose up --build
   ```
3. Akses layanan:
   - **Frontend Dashboard**: `http://localhost:8080`
   - **Backend API Docs**: `http://localhost:8000/docs`
   - **AI Inference Docs**: `http://localhost:8001/docs`
   - **MLflow UI**: `http://localhost:5000`

## Alur Evaluasi & MLOps (Tanpa Training — DVC + MLflow)

```bash
pip install -r ml/requirements.txt
# Jalankan MLflow server (bisa via docker compose up -d mlflow-service)
make preprocess
make evaluate
make benchmark
# Atau jalankan otomatis lewat DVC:
dvc init && dvc repro
```

## Alur Deployment ke Minikube (WSL2)

```bash
# 1. Start Minikube (driver docker) + metrics-server
minikube start --driver=docker --cpus=4 --memory=4096
minikube addons enable metrics-server

# 2. Build & Push image ke GHCR
export GHCR_USER=<username_github_anda>
echo $GHCR_TOKEN | docker login ghcr.io -u $GHCR_USER --password-stdin
make build
make image-sizes
make push

# 3. Ganti 'your-github-username' pada k8s/05-inference.yaml, 06-backend.yaml, 07-frontend.yaml lalu deploy:
make deploy
make deploy-monitoring
make verify
make port-forward
```

## Eksperimen Resource Management & Sistem Operasi

- **Skenario 1 (Under-provisioned)**:
  ```bash
  kubectl patch deployment inference-service -n sentimentflow --patch-file k8s/scenarios/inference-scenario1-underprovisioned.yaml
  bash loadtest/run_scenarios.sh scenario1 http://localhost:8080
  make inspect-cgroups
  ```
- **Skenario 2 (Hasil Profiling)**:
  ```bash
  kubectl patch deployment inference-service -n sentimentflow --patch-file k8s/scenarios/inference-scenario2-profiled.yaml
  bash loadtest/run_scenarios.sh scenario2 http://localhost:8080
  make inspect-cgroups
  ```
- **Uji Self-Healing**:
  ```bash
  make self-heal
  ```

Lihat panduan lengkap langkah demi langkah pada [`docs/TAHAP_PENGEMBANGAN.md`](docs/TAHAP_PENGEMBANGAN.md).
