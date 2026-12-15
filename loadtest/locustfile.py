"""
Locust Load Test Script untuk SentimentFlow (Resource Management & OS Analysis).
Mendukung variasi konkurensi (1, 10, 50) dan panjang teks (pendek, sedang, panjang).

Contoh jalankan:
  locust -f loadtest/locustfile.py --host=http://localhost:8080 --headless -u 10 -r 5 -t 2m --csv=loadtest/results/s1_c10
"""

import os
import random
from locust import HttpUser, between, task

SHORT_REVIEWS = [
    "Barangnya bagus banget, pengiriman cepat!",
    "Kecewa berat, barang rusak saat sampai.",
    "Lumayan sesuai harga, standar saja.",
    "Admin sangat ramah dan responsif, mantap!",
    "Pengemasan kurang rapi, agak penyok sedikit.",
]

MEDIUM_REVIEWS = [
    (
        "Saya memesan produk ini tiga hari lalu dan baru tiba hari ini. Kualitas bahan "
        "cukup memuaskan untuk harga segini, jahitan rapi dan warna sesuai gambar katalog. "
        "Pelayanan penjual juga baik saat ditanya soal ukuran."
    ),
    (
        "Sayang sekali paket terlambat datang hampir seminggu dan kotak luarnya sobek. "
        "Untungnya barang di dalam masih bisa menyala, walaupun ada goresan halus di bagian "
        "belakang. Mohon evaluasi ekspedisi dan bubble wrap ke depannya."
    ),
    (
        "Produk bekerja sesuai fungsi dasarnya, tidak ada kelebihan khusus namun juga tidak "
        "ada kekurangan fatal. Pengiriman standar dua hari sampai ke Surabaya."
    ),
]

LONG_REVIEWS = [
    (
        "Pengalaman berbelanja di toko ini secara keseluruhan cukup memuaskan meskipun ada "
        "beberapa catatan penting untuk perbaikan layanan. Pertama, respon customer service "
        "sangat cepat ketika saya menanyakan ketersediaan stok dan varian warna sebelum checkout. "
        "Kedua, proses pengemasan membutuhkan waktu dua hari kerja sebelum diserahkan ke pihak "
        "ekspedisi, sehingga paket tiba sedikit lebih lambat dari estimasi awal. Namun ketika "
        "paket dibuka, semua item lengkap, segel masih utuh, kualitas material terasa kokoh, "
        "dan fungsi utama berjalan lancar tanpa kendala. Dengan sedikit peningkatan di kecepatan "
        "pengiriman serta tambahan kartu garansi resmi berbahasa Indonesia, toko ini bisa menjadi "
        "langganan utama saya untuk pembelian berikutnya."
    ),
    (
        "Sangat kecewa dengan pembelian kali ini karena barang yang dikirimkan berbeda dengan "
        "deskripsi pada halaman produk. Di foto terlihat bahan tebal dan warna hitam doff, tetapi "
        "yang datang justru tipis dan warnanya pudar. Selain itu, ketika saya mengajukan komplain "
        "melalui fitur chat aplikasi, balasan admin memakan waktu lebih dari dua hari dan terkesan "
        "kurang solutif. Proses pengembalian dana pun berbelit-belit. Semoga pihak pengelola toko "
        "segera memperbaiki kontrol kualitas sebelum pengiriman agar pelanggan lain tidak mengalami "
        "hal serupa."
    ),
]

TEXT_MODE = os.getenv("TEXT_LENGTH_MODE", "mixed").lower()  # short | medium | long | mixed
TARGET_ENDPOINT = os.getenv("TARGET_ENDPOINT", "/api/analyze")


class SentimentFlowUser(HttpUser):
    wait_time = between(0.2, 0.8)

    def _pick_review(self) -> str:
        if TEXT_MODE == "short":
            return random.choice(SHORT_REVIEWS)
        if TEXT_MODE == "medium":
            return random.choice(MEDIUM_REVIEWS)
        if TEXT_MODE == "long":
            return random.choice(LONG_REVIEWS)
        # mixed: distribusi seimbang pendek, sedang, panjang
        pool = random.choice([SHORT_REVIEWS, MEDIUM_REVIEWS, LONG_REVIEWS])
        return random.choice(pool)

    @task(8)
    def analyze_review(self):
        text = self._pick_review()
        self.client.post(
            TARGET_ENDPOINT,
            json={"text": text, "category": "Auto"},
            name=f"{TARGET_ENDPOINT} [{TEXT_MODE}]",
        )

    @task(2)
    def fetch_stats(self):
        if TARGET_ENDPOINT.startswith("/api"):
            self.client.get("/api/stats", name="/api/stats")
