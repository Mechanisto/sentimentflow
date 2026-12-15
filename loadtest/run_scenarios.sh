#!/usr/bin/env bash
# Script menjalankan load test Locust untuk Skenario 1 & Skenario 2
# pada variasi konkurensi (1, 10, 50) dan panjang teks (short, medium, long).
# Penggunaan:
#   bash loadtest/run_scenarios.sh scenario1 http://localhost:8080

set -euo pipefail

SCENARIO="${1:-scenario1}"
HOST="${2:-http://localhost:8080}"
DURATION="${DURATION:-90s}"
OUT_DIR="loadtest/results/${SCENARIO}"
mkdir -p "${OUT_DIR}"

echo "=== Menjalankan Load Test SentimentFlow: ${SCENARIO} (Host: ${HOST}) ==="

for USERS in 1 10 50; do
  for MODE in short medium long; do
    PREFIX="${OUT_DIR}/u${USERS}_${MODE}"
    echo "[RUN] users=${USERS} | text_mode=${MODE} | duration=${DURATION}"
    TEXT_LENGTH_MODE="${MODE}" locust \
      -f loadtest/locustfile.py \
      --host="${HOST}" \
      --headless \
      -u "${USERS}" \
      -r "${USERS}" \
      -t "${DURATION}" \
      --csv="${PREFIX}" \
      --only-summary
    sleep 10
  done
done

echo "[DONE] Semua hasil CSV tersimpan di ${OUT_DIR}"
