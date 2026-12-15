const API_BASE = "";

let sentimentChart = null;
let categoryChart = null;

async function checkHealth() {
  const badge = document.getElementById("statusBadge");
  try {
    const res = await fetch(`${API_BASE}/api/stats`);
    if (res.ok) {
      badge.textContent = "Sistem Aktif";
      badge.style.borderColor = "#16a34a";
      badge.style.color = "#86efac";
    } else {
      badge.textContent = "Backend Bermasalah";
    }
  } catch {
    badge.textContent = "Offline";
  }
}

async function loadStats() {
  const res = await fetch(`${API_BASE}/api/stats`);
  if (!res.ok) return;
  const data = await res.json();

  document.getElementById("kpiTotal").textContent = data.total_reviews;
  document.getElementById("kpiPos").textContent = data.sentiment_distribution.positive || 0;
  document.getElementById("kpiNeu").textContent = data.sentiment_distribution.neutral || 0;
  document.getElementById("kpiNeg").textContent = data.sentiment_distribution.negative || 0;
  document.getElementById("kpiLatency").textContent = `${data.avg_inference_time_ms} ms`;

  renderSentimentChart(data.sentiment_distribution);
  renderCategoryChart(data.category_distribution);
}

function renderSentimentChart(dist) {
  const ctx = document.getElementById("sentimentChart").getContext("2d");
  const values = [dist.positive || 0, dist.neutral || 0, dist.negative || 0];

  if (sentimentChart) sentimentChart.destroy();
  sentimentChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Positive", "Neutral", "Negative"],
      datasets: [
        {
          data: values,
          backgroundColor: ["#16a34a", "#d97706", "#dc2626"],
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom" } },
    },
  });
}

function renderCategoryChart(catDist) {
  const ctx = document.getElementById("categoryChart").getContext("2d");
  const categories = Object.keys(catDist);
  const pos = categories.map((c) => catDist[c].positive || 0);
  const neu = categories.map((c) => catDist[c].neutral || 0);
  const neg = categories.map((c) => catDist[c].negative || 0);

  if (categoryChart) categoryChart.destroy();
  categoryChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: categories.length ? categories : ["Belum ada data"],
      datasets: [
        { label: "Positive", data: pos, backgroundColor: "#16a34a" },
        { label: "Neutral", data: neu, backgroundColor: "#d97706" },
        { label: "Negative", data: neg, backgroundColor: "#dc2626" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { x: { stacked: true }, y: { stacked: true, beginAtZero: true } },
    },
  });
}

async function loadHistory() {
  const sent = document.getElementById("filterSentiment").value;
  const cat = document.getElementById("filterCategory").value;
  const params = new URLSearchParams({ sentiment: sent, category: cat, limit: "50" });

  const res = await fetch(`${API_BASE}/api/history?${params.toString()}`);
  if (!res.ok) return;
  const rows = await res.json();
  const tbody = document.getElementById("historyBody");

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="empty">Belum ada data sesuai filter.</td></tr>';
    return;
  }

  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td>${r.id}</td>
        <td>${escapeHtml(r.original_text)}</td>
        <td><span class="pill pill-${r.sentiment}">${r.sentiment}</span></td>
        <td>${(r.score * 100).toFixed(1)}%</td>
        <td>${escapeHtml(r.category)}</td>
        <td><code>${escapeHtml(r.model_variant)}</code></td>
        <td>${r.inference_time_ms} ms</td>
      </tr>`
    )
    .join("");
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

document.getElementById("singleForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("btnAnalyze");
  const box = document.getElementById("singleResult");
  const text = document.getElementById("reviewText").value.trim();
  const category = document.getElementById("reviewCategory").value;

  btn.disabled = true;
  box.classList.remove("hidden");
  box.textContent = "Menganalisis ulasan...";

  try {
    const res = await fetch(`${API_BASE}/api/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, category }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal menganalisis");

    box.innerHTML = `
      <strong>Hasil:</strong> <span class="pill pill-${data.sentiment}">${data.sentiment}</span>
      (${(data.score * 100).toFixed(1)}%) • Kategori: <strong>${escapeHtml(data.category)}</strong>
      • Model: <code>${escapeHtml(data.model_variant)}</code> • ${data.inference_time_ms} ms
    `;
    document.getElementById("reviewText").value = "";
    await Promise.all([loadStats(), loadHistory()]);
  } catch (err) {
    box.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("csvForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("btnUploadCsv");
  const box = document.getElementById("csvResult");
  const fileInput = document.getElementById("csvFile");
  if (!fileInput.files.length) return;

  btn.disabled = true;
  box.classList.remove("hidden");
  box.textContent = "Mengunggah dan memproses CSV...";

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  try {
    const res = await fetch(`${API_BASE}/api/analyze/csv`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal memproses CSV");

    box.innerHTML = `
      <strong>Selesai!</strong> ${data.processed} ulasan diproses menggunakan
      <code>${escapeHtml(data.model_variant)}</code> dalam ${data.total_inference_time_ms} ms.
    `;
    fileInput.value = "";
    await Promise.all([loadStats(), loadHistory()]);
  } catch (err) {
    box.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("filterSentiment").addEventListener("change", loadHistory);
document.getElementById("filterCategory").addEventListener("change", loadHistory);
document.getElementById("btnRefresh").addEventListener("click", () => {
  loadStats();
  loadHistory();
});

window.addEventListener("DOMContentLoaded", () => {
  checkHealth();
  loadStats();
  loadHistory();
});
