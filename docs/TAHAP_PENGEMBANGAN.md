# Tahap-Tahap Pengembangan Proyek SentimentFlow (Hari 1 – Hari 14)

Dokumen ini memetakan eksekusi proyek **SentimentFlow** dari awal hingga demo akhir dan penyusunan laporan menggunakan model **IndoBERT Pretrained (`taufiqdp/indonesian-sentiment`) langsung dari Hugging Face tanpa proses training ulang**.

## Tahap 1 — Setup Lingkungan, Repositori & Dataset Evaluasi (Hari 1)
**Penanggung Jawab**: Semua anggota (Silvia, Christofarel, Camellia)

1. **Konfigurasi WSL2 & Filesystem Linux**:
   - Salin `.wslconfig.example` ke `C:\Users\<NamaUser>\.wslconfig`, lalu restart WSL (`wsl --shutdown`).
   - Simpan repositori proyek di filesystem Linux native (mis. `~/projects/sentimentflow`, **bukan** `/mnt/c/`) agar I/O Docker & Minikube cepat dan stabil.
2. **Setup Minikube & Addons**:
   ```bash
   minikube start --driver=docker --cpus=4 --memory=4096
   minikube addons enable metrics-server
   kubectl get nodes
   ```
3. **Inisialisasi Git & DVC**:
   ```bash
   git init
   dvc init
   ```
4. **Unduh & Preprocess Dataset IndoNLU (SmSA) untuk Evaluasi**:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r ml/requirements.txt
   make preprocess
   ```
   - **Verifikasi**: Pastikan `data/processed/test.csv` terbentuk dengan distribusi 3 kelas (`positive`, `neutral`, `negative`).

## Tahap 2 — Evaluasi Model Pretrained, Logging MLflow & Docker Awal (Hari 2 – 3)
**Penanggung Jawab**:
- **Silvia (A1)**: Jalankan MLflow server, lalu jalankan evaluasi model pretrained `taufiqdp/indonesian-sentiment` pada split test SmSA (tanpa training) serta benchmark panjang teks.
  ```bash
  docker compose up -d mlflow-service
  export MLFLOW_TRACKING_URI=http://localhost:5000
  make evaluate
  make benchmark
  ```
  - Periksa di MLflow UI (`http://localhost:5000`): pastikan parameter (`hf_model_name`, `max_length`, `training_performed=False`), metrik (`test_accuracy`, `test_precision_macro`, `test_recall_macro`, `test_macro_f1`, `inference_p95_ms`, `process_rss_mb`), serta artefak `confusion_matrix.png` dan `classification_report.txt` tercatat rapi.
  - Jalankan `dvc repro` dan commit pasangan `git commit` (kode + `dvc.lock` + `models/indobert_pretrained/metrics.json`).
- **Christofarel (A2)**: Verifikasi kerangka `backend/` (FastAPI + SQLite/PostgreSQL + `/metrics`) dan `frontend/` (dashboard input ulasan, upload CSV, grafik Chart.js, tabel riwayat).
- **Camellia (A3)**: Uji build Dockerfile multi-stage non-root untuk `frontend`, `backend`, dan `inference`, lalu catat ukuran image (`make image-sizes`).

## Tahap 3 — AI Inference Service & Integrasi End-to-End Lokal (Hari 4 – 5)
**Penanggung Jawab**: Semua anggota (Target: integrasi lokal selesai paling lambat Hari 5)

1. Jalankan seluruh layanan dengan Docker Compose:
   ```bash
   cp .env.example .env
   docker compose up --build
   ```
   - Saat pertama kali dijalankan, `inference-service` akan langsung mengunduh `taufiqdp/indonesian-sentiment` dari Hugging Face (dan menyimpannya di volume cache).
2. **Checklist Verifikasi End-to-End**:
   - Buka `http://localhost:8080`, kirim 1 ulasan bahasa Indonesia -> pastikan sentimen, skor, kategori, dan latency muncul serta tersimpan di tabel riwayat.
   - Unggah `loadtest/sample_reviews.csv` -> pastikan seluruh baris diproses, grafik Doughnut & Stacked Bar terbarui.
   - Cek endpoint metrik: `curl http://localhost:8000/metrics` dan `curl http://localhost:8001/metrics`.

## Tahap 4 — Manifest Kubernetes, GHCR & Makefile Deployment (Hari 6 – 7)
**Penanggung Jawab**: Camellia (utama), Christofarel

1. **Publikasi Image ke GitHub Container Registry (GHCR)**:
   ```bash
   export GHCR_USER=<username_github_anda>
   echo $GHCR_TOKEN | docker login ghcr.io -u $GHCR_USER --password-stdin
   make build
   make image-sizes   # Catat ukuran image untuk laporan!
   make push
   ```
2. **Perbarui nama image** (`your-github-username`) pada `k8s/05-inference.yaml`, `k8s/06-backend.yaml`, dan `k8s/07-frontend.yaml`.
3. **Deploy ke Cluster Minikube**:
   ```bash
   make deploy
   make verify
   ```
4. **Verifikasi Objek Kubernetes**:
   - Pastikan Init Container `model-downloader` selesai mengunduh `taufiqdp/indonesian-sentiment` ke `/models/indobert_pretrained` (`Init:Completed`) dan readiness probe `/ready` pada `inference-service` berstatus `1/1 Running` hanya setelah model termuat.
   - Pastikan `backend-sqlite-pvc` dan `mlflow-pvc` berstatus `Bound`.
   - Akses frontend via `make port-forward` (`http://localhost:8080`) atau `minikube service frontend-service -n sentimentflow`.

## Tahap 5 — Monitoring Prometheus + Grafana, HPA & Self-Healing (Hari 8 – 9)
**Penanggung Jawab**: Camellia, Christofarel

1. **Install `kube-prometheus-stack` via Helm**:
   ```bash
   make deploy-monitoring
   kubectl get pods -n monitoring
   ```
2. **Import Dashboard Grafana**:
   - Akses Grafana (`kubectl port-forward -n monitoring svc/monitoring-grafana 3000:80`, login `admin` / `admin`).
   - Import file `k8s/monitoring/grafana-dashboard.json`.
   - Pastikan panel Latency p50/p95/p99, Throughput, Distribusi Prediksi, CPU + CFS Throttling (cAdvisor), Memory Working Set, Restarts/OOMKilled, dan HPA Replicas menerima data.
3. **Uji Self-Healing**:
   ```bash
   make self-heal
   ```
   - Dokumentasikan screenshot pod yang dihapus lalu otomatis dibuat ulang oleh ReplicaSet hingga kembali `Running` dan `Ready`.

## Tahap 6 — Profiling, Load Test (Locust) & Eksperimen 2 Skenario (Hari 10 – 12)
**Penanggung Jawab**: Camellia (utama), Christofarel, Silvia

Tutup aplikasi lain di laptop agar hasil beban pada WSL2 konsisten. Catat spesifikasi CPU/RAM laptop & `.wslconfig`.

1. **Profiling Awal (Baseline)**:
   - Ukur konsumsi CPU & memori saat *idle*, *1 request*, dan *beban puncak* menggunakan `kubectl top pods -n sentimentflow` dan Grafana cAdvisor.
   - Tentukan nilai final Skenario 2 (`requests` = P50 tipikal, `limits` = P95/P99 + headroom) dan perbarui `k8s/scenarios/inference-scenario2-profiled.yaml`.
2. **Jalankan Skenario 1 (Under-provisioned: CPU limit 0.5 core, Memory limit 1 GiB)**:
   ```bash
   kubectl patch deployment inference-service -n sentimentflow --patch-file k8s/scenarios/inference-scenario1-underprovisioned.yaml
   kubectl rollout status deployment/inference-service -n sentimentflow
   bash loadtest/run_scenarios.sh scenario1 http://localhost:8080
   make inspect-cgroups > loadtest/results/scenario1_cgroups.txt
   ```
   - Amati lonjakan `nr_throttled` / `throttled_usec`, kenaikan p95/p99 latency, dan kejadian `OOMKilled` (`oom_kill > 0` atau `Last State: Terminated (OOMKilled)`).
3. **Jalankan Skenario 2 (Hasil Profiling)**:
   ```bash
   kubectl patch deployment inference-service -n sentimentflow --patch-file k8s/scenarios/inference-scenario2-profiled.yaml
   kubectl rollout status deployment/inference-service -n sentimentflow
   bash loadtest/run_scenarios.sh scenario2 http://localhost:8080
   make inspect-cgroups > loadtest/results/scenario2_cgroups.txt
   ```
   - Bandingkan performa, stabilitas (0 OOMKilled), penurunan CFS throttling, dan waktu scale-up HPA (min 1 -> max 4 replika).

## Tahap 7 — Analisis Konsep Sistem Operasi & Penulisan Laporan (Hari 13)
**Penanggung Jawab**: Semua anggota

Kaitkan seluruh data eksperimen dengan 3 konsep Sistem Operasi wajib:
1. **Penjadwalan CPU (CFS) & CPU Throttling**:
   - Tunjukkan pembacaan `/sys/fs/cgroup/cpu.max` (mis. `50000 100000` untuk 0.5 core) dan `cpu.stat` (`nr_throttled`, `throttled_usec`).
   - Analisis korelasi langsung antara CFS throttling pada Skenario 1 dengan lonjakan p95/p99 latency saat konkurensi naik dari 1 -> 10 -> 50.
2. **Manajemen Memori & OOM Killer**:
   - Analisis *working set* memori model transformer IndoBERT saat idle vs beban puncak dan variasi panjang teks (`pendek`, `sedang`, `panjang`).
   - Tunjukkan `/sys/fs/cgroup/memory.max` vs `memory.current` dan `memory.events` (`oom_kill`), serta bagaimana konfigurasi hasil profiling di Skenario 2 mencegah `OOMKilled` tanpa pemborosan.
3. **cgroups v2 & Namespaces**:
   - Lampirkan bukti isolasi proses/user non-root (`id`, `/proc/1/ns`) dan pembatasan resource per container antar skenario.

## Tahap 8 — Gladi Bersih Demo & Finalisasi (Hari 14)
**Penanggung Jawab**: Semua anggota

- Pastikan seluruh repositori, hasil MLflow, screenshot Grafana, tabel perbandingan Skenario 1 vs Skenario 2, dan bukti cgroups v2 lengkap untuk presentasi demo end-to-end.
