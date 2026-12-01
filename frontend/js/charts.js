/**
 * TruthLens Chart.js helpers and animated SVG Circular AI Gauge.
 */
const activeCharts = {};

export function destroyChart(canvasId) {
  if (activeCharts[canvasId]) {
    activeCharts[canvasId].destroy();
    delete activeCharts[canvasId];
  }
}

export function renderCircularGauge(container, aiProb) {
  if (!container) return;
  const pct = Math.max(0, Math.min(100, Number(aiProb) || 0));
  const radius = 74;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - pct / 100);

  let strokeColor = "#10b981"; // green
  if (pct >= 60) strokeColor = "#ef4444"; // red
  else if (pct >= 40) strokeColor = "#f59e0b"; // yellow uncertain

  container.innerHTML = `
    <div class="gauge-wrap">
      <svg viewBox="0 0 180 180" width="190" height="190" aria-label="AI probability gauge ${pct}%">
        <defs>
          <linearGradient id="gauge-grad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="${strokeColor}"/>
            <stop offset="100%" stop-color="#6366f1"/>
          </linearGradient>
        </defs>
        <circle cx="90" cy="90" r="${radius}" fill="none" stroke="rgba(148,163,184,0.18)" stroke-width="14"/>
        <circle cx="90" cy="90" r="${radius}" fill="none" stroke="url(#gauge-grad)"
                stroke-width="14" stroke-linecap="round"
                stroke-dasharray="${circumference}" stroke-dashoffset="${circumference}"
                transform="rotate(-90 90 90)"
                style="transition: stroke-dashoffset 0.9s cubic-bezier(0.22, 1, 0.36, 1);"
                id="gauge-arc"/>
      </svg>
      <div class="gauge-center">
        <div class="gauge-pct" style="color:${strokeColor}">${pct.toFixed(1)}%</div>
        <div class="gauge-label">AI Signal</div>
      </div>
    </div>
  `;

  requestAnimationFrame(() => {
    const arc = container.querySelector("#gauge-arc");
    if (arc) arc.style.strokeDashoffset = String(offset);
  });
}

export function renderSignalBarChart(canvasId, signalBreakdown) {
  if (typeof Chart === "undefined") return;
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  destroyChart(canvasId);

  const valid = (signalBreakdown || []).filter((s) => s.score !== null && s.score !== undefined);
  if (!valid.length) return;

  activeCharts[canvasId] = new Chart(canvas, {
    type: "bar",
    data: {
      labels: valid.map((s) => s.name),
      datasets: [
        {
          label: "AI Likelihood (%)",
          data: valid.map((s) => s.score),
          backgroundColor: valid.map((s) =>
            s.score >= 60 ? "rgba(239, 68, 68, 0.72)" : s.score >= 40 ? "rgba(245, 158, 11, 0.72)" : "rgba(16, 185, 129, 0.72)"
          ),
          borderRadius: 8,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      layout: { padding: { bottom: 12 } },
      scales: {
        y: { beginAtZero: true, max: 100, grid: { color: "rgba(148,163,184,0.12)" }, ticks: { color: "#94a3b8" } },
        x: { grid: { display: false }, ticks: { color: "#94a3b8", font: { size: 10 }, maxRotation: 25, autoSkip: false } },
      },
      plugins: { legend: { display: false } },
    },
  });
}

export function renderSplitDoughnutChart(canvasId, aiProb, realProb) {
  if (typeof Chart === "undefined") return;
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  destroyChart(canvasId);

  activeCharts[canvasId] = new Chart(canvas, {
    type: "doughnut",
    data: {
      labels: ["AI-Generated %", "Real / Human %"],
      datasets: [
        {
          data: [aiProb, realProb],
          backgroundColor: ["rgba(239, 68, 68, 0.8)", "rgba(16, 185, 129, 0.8)"],
          borderWidth: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "66%",
      plugins: { legend: { labels: { color: "#94a3b8" } } },
    },
  });
}

export function renderVideoTimelineChart(canvasId, frames) {
  if (typeof Chart === "undefined") return;
  const canvas = document.getElementById(canvasId);
  if (!canvas || !frames?.length) return;
  destroyChart(canvasId);

  activeCharts[canvasId] = new Chart(canvas, {
    type: "line",
    data: {
      labels: frames.map((f) => `${f.timestamp_sec}s`),
      datasets: [
        {
          label: "Frame AI %",
          data: frames.map((f) => f.ai_probability),
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.16)",
          fill: true,
          tension: 0.35,
          pointRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, max: 100, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.12)" } },
        x: { ticks: { color: "#94a3b8" }, grid: { display: false } },
      },
      plugins: { legend: { labels: { color: "#94a3b8" } } },
    },
  });
}
