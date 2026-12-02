/**
 * TruthLens UI helpers: toasts, progress stepper, history, and result renderers.
 */
import { renderCircularGauge, renderSignalBarChart, renderSplitDoughnutChart } from "./charts.js";

const HISTORY_KEY = "truthlens_history_v1";

export function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function showToast(message, durationMs = 3400) {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    setTimeout(() => el.remove(), 250);
  }, durationMs);
}

export function setProgressState(containerId, visible, percent = 25, label = "Analyzing...") {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!visible) {
    el.classList.add("hidden");
    el.innerHTML = "";
    return;
  }
  el.classList.remove("hidden");
  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.88rem;font-weight:600;">
      <span>${escapeHtml(label)}</span>
      <span>${Math.round(percent)}%</span>
    </div>
    <div class="progress-track"><div class="progress-fill" style="width:${Math.min(100, Math.max(5, percent))}%"></div></div>
    <div class="skeleton-line" style="width:92%"></div>
    <div class="skeleton-line" style="width:74%"></div>
  `;
}

export function getBadgeClass(aiProb) {
  if (aiProb >= 60) return "badge-red";
  if (aiProb >= 40) return "badge-yellow";
  return "badge-green";
}

export function saveToHistory(entry) {
  try {
    const current = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    const compact = {
      id: Date.now().toString(36),
      timestamp: new Date().toISOString(),
      modality: entry.modality,
      verdict: entry.verdict || entry.overall_verdict || entry.risk_level || "Completed",
      score: entry.ai_probability ?? entry.misinformation_risk_pct ?? entry.risk_score ?? null,
      preview: entry.preview || "",
      payload: entry,
    };
    const next = [compact, ...current].slice(0, 25);
    localStorage.setItem(HISTORY_KEY, JSON.stringify(next));
  } catch {
    /* ignore storage quota errors */
  }
}

export function getHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

export function clearHistory() {
  localStorage.removeItem(HISTORY_KEY);
}

export function renderTextResult(container, data, onAskAi, onDownloadReport) {
  if (!container) return;
  const badgeCls = getBadgeClass(data.ai_probability);
  const uncertainTag = data.uncertain_band?.in_band
    ? `<span class="badge badge-yellow">In Uncertain Band (40%–60%)</span>`
    : "";

  const sentencesHtml = (data.sentences || [])
    .map(
      (s) =>
        `<span class="sent-chip sent-${escapeHtml(s.highlight)}" title="AI Likelihood: ${s.ai_probability}%">${escapeHtml(s.text)}</span>`
    )
    .join(" ");

  const reasonsHtml = (data.reasons || [])
    .map((r) => `<li dir="auto" style="margin-bottom:0.45rem;">${escapeHtml(r)}</li>`)
    .join("");

  const langLabel = data.language ? `${data.language.name} (${data.language.code})` : "Unknown";

  container.innerHTML = `
    <div class="glass-card" style="margin-top:1.25rem;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.75rem;margin-bottom:1.25rem;">
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.6rem;">
          <span class="badge ${badgeCls}">${escapeHtml(data.verdict)}</span>
          ${uncertainTag}
          <span class="badge badge-blue">Confidence: ${data.confidence}%</span>
          <span class="badge badge-blue">Lang: ${escapeHtml(langLabel)}</span>
        </div>
        <div style="display:flex;gap:0.5rem;">
          <button class="btn-secondary" id="btn-result-ask-ai">Ask AI Assistant</button>
          <button class="btn-primary" id="btn-result-pdf-report">Download PDF Report</button>
        </div>
      </div>

      <div class="grid-2" style="align-items:center;">
        <div style="text-align:center;">
          <div id="text-gauge-mount"></div>
          <div style="display:flex;justify-content:center;gap:1.25rem;margin-top:0.6rem;font-size:0.88rem;">
            <span><strong style="color:#ef4444;">${data.ai_probability}%</strong> AI-Generated</span>
            <span><strong style="color:#10b981;">${data.real_probability}%</strong> Real / Human</span>
          </div>
          <div style="font-size:0.78rem;color:var(--text-muted);margin-top:0.25rem;">Uncertain Band: 40%–60%</div>
        </div>
        <div style="height:220px;">
          <canvas id="text-signal-chart"></canvas>
        </div>
      </div>

      <div style="margin-top:1.5rem;">
        <h3 style="font-size:1rem;margin-bottom:0.6rem;">Key Signals & Reasoning</h3>
        <ul style="padding-inline-start:1.25rem;color:var(--text-secondary);font-size:0.92rem;">${reasonsHtml}</ul>
      </div>

      <div style="margin-top:1.5rem;">
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.65rem;">
          <h3 style="font-size:1rem;">Per-Sentence Highlight Map</h3>
          <div style="display:flex;gap:0.5rem;font-size:0.76rem;">
            <span class="badge badge-green">Human (&lt;40%)</span>
            <span class="badge badge-yellow">Uncertain (40–60%)</span>
            <span class="badge badge-red">AI (≥60%)</span>
          </div>
        </div>
        <div class="sentence-map ${data.language?.rtl ? "urdu-text" : ""}">${sentencesHtml || "No sentence breakdown available."}</div>
      </div>

      <div class="grid-2" style="margin-top:1.25rem;">
        <div style="height:180px;"><canvas id="text-split-chart"></canvas></div>
        <div style="font-size:0.86rem;color:var(--text-secondary);display:grid;grid-template-columns:1fr 1fr;gap:0.6rem;align-content:center;">
          <div>Words: <strong>${data.metrics?.word_count ?? "-"}</strong></div>
          <div>Sentences: <strong>${data.metrics?.sentence_count ?? "-"}</strong></div>
          <div>Perplexity: <strong>${data.metrics?.perplexity ?? "N/A"}</strong></div>
          <div>Burstiness CV: <strong>${data.metrics?.burstiness_cv ?? "N/A"}</strong></div>
          <div>Lexical Diversity: <strong>${data.metrics?.lexical_diversity ?? "-"}</strong></div>
          <div>Repetition: <strong>${data.metrics?.ngram_repetition_pct ?? 0}%</strong></div>
        </div>
      </div>

      <div class="disclaimer-box">${escapeHtml(data.disclaimer)}</div>
    </div>
  `;

  renderCircularGauge(container.querySelector("#text-gauge-mount"), data.ai_probability);
  renderSignalBarChart("text-signal-chart", data.signal_breakdown);
  renderSplitDoughnutChart("text-split-chart", data.ai_probability, data.real_probability);

  container.querySelector("#btn-result-ask-ai")?.addEventListener("click", () => onAskAi(data));
  container.querySelector("#btn-result-pdf-report")?.addEventListener("click", () => onDownloadReport(data));
}

export function renderImageResult(container, data, onAskAi, onDownloadReport) {
  if (!container) return;
  const badgeCls = getBadgeClass(data.ai_probability);
  const n = data.grid.length;
  const cells = data.grid.flat().map((v) => `<div class="heat-cell">${Math.round(v)}</div>`).join("");
  const reasons = (data.reasons || []).map((r) => `<li style="margin-bottom:0.4rem;">${escapeHtml(r)}</li>`).join("");
  const meta = data.metadata || {};
  container.innerHTML = `
    <div class="glass-card" style="margin-top:1.25rem;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:0.75rem;margin-bottom:1rem;">
        <div style="display:flex;flex-wrap:wrap;gap:0.6rem;align-items:center;">
          <span class="badge ${badgeCls}">${escapeHtml(data.verdict)}</span>
          <span class="badge badge-blue">${escapeHtml(data.category_label)}</span>
          <span class="badge badge-blue">Confidence: ${data.confidence}%</span>
          ${data.uncertain_band?.in_band ? '<span class="badge badge-yellow">In Uncertain Band (40%–60%)</span>' : ""}
        </div>
        <div style="display:flex;gap:0.5rem;">
          <button class="btn-secondary" id="btn-img-ask">Ask AI Assistant</button>
          <button class="btn-primary" id="btn-img-pdf">Download PDF Report</button>
        </div>
      </div>
      <div class="grid-2" style="align-items:start;">
        <div style="text-align:center;">
          <div class="heat-wrap" id="heat-wrap">
            <img src="${data.preview_jpeg}" alt="Analysed image" />
            <img class="heat" id="heat-overlay" src="${data.heatmap_png}" alt="Suspicious region heatmap" />
            <div class="heat-grid" style="grid-template-columns:repeat(${n},1fr);grid-template-rows:repeat(${n},1fr);">${cells}</div>
          </div>
          <div style="margin-top:0.6rem;font-size:0.82rem;color:var(--text-secondary);">
            <label><input type="checkbox" id="heat-toggle" checked /> Show heatmap (red = more suspicious, numbers = region AI %)</label>
          </div>
        </div>
        <div>
          <div id="img-gauge-mount"></div>
          <div style="display:flex;justify-content:center;gap:1.25rem;margin-top:0.6rem;font-size:0.88rem;">
            <span><strong style="color:#ef4444;">${data.ai_probability}%</strong> AI-Generated</span>
            <span><strong style="color:#10b981;">${data.real_probability}%</strong> Real</span>
          </div>
        </div>
      </div>
      <div style="height:220px;margin-top:1.25rem;"><canvas id="img-signal-chart"></canvas></div>
      <div style="margin-top:1.25rem;"><h3 style="font-size:1rem;margin-bottom:0.5rem;">Key Signals & Reasoning</h3>
        <ul style="padding-inline-start:1.25rem;color:var(--text-secondary);font-size:0.92rem;">${reasons}</ul></div>
      <div style="margin-top:0.75rem;font-size:0.85rem;color:var(--text-secondary);">
        EXIF: ${meta.has_exif ? "present" : "none"} · Camera: ${escapeHtml(meta.camera || "n/a")} · Software: ${escapeHtml(meta.software || "n/a")} · C2PA: ${meta.c2pa_manifest ? "found" : "not found"}
      </div>
      <div class="disclaimer-box">${escapeHtml(data.disclaimer)}</div>
    </div>`;
  renderCircularGauge(container.querySelector("#img-gauge-mount"), data.ai_probability);
  renderSignalBarChart("img-signal-chart", data.signal_breakdown);
  container.querySelector("#heat-toggle")?.addEventListener("change", (e) => {
    const on = e.target.checked;
    container.querySelector("#heat-overlay").style.opacity = on ? "0.85" : "0";
    container.querySelector(".heat-grid").style.display = on ? "grid" : "none";
  });
  container.querySelector("#btn-img-ask")?.addEventListener("click", () => onAskAi(data));
  container.querySelector("#btn-img-pdf")?.addEventListener("click", () => onDownloadReport(data));
}

export function renderPrivacyResult(container, data, onDownloadReport, onAskAi) {
  if (!container) return;
  const lvl = data.risk_level;
  const cls = lvl === "High" ? "badge-red" : lvl === "Medium" ? "badge-yellow" : "badge-green";
  const text = data.scanned_text || "";
  let html = "", cur = 0;
  for (const f of data.findings) {
    html += escapeHtml(text.slice(cur, f.start));
    html += `<mark class="pii pii-${escapeHtml(f.category)}" title="${escapeHtml(f.category)}">${escapeHtml(f.text)}</mark>`;
    cur = f.end;
  }
  html += escapeHtml(text.slice(cur));
  const rows = data.by_category.map((c) => `<tr><td>${escapeHtml(c.label)}</td><td>${c.count}</td><td>${c.examples.map(escapeHtml).join(", ")}</td></tr>`).join("");
  const nerBadge = data.ner_available
    ? ""
    : '<span class="badge badge-blue">Contextual Name/Org NER active</span>';
  container.innerHTML = `
    <div class="glass-card" style="margin-top:1.25rem;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:0.6rem;align-items:center;margin-bottom:1rem;">
        <div style="display:flex;flex-wrap:wrap;gap:0.6rem;align-items:center;">
          <span class="badge ${cls}">Privacy Risk: ${escapeHtml(lvl)}</span>
          <span class="badge badge-blue">Score ${data.risk_score}/100</span>
          <span class="badge badge-blue">${data.total_findings} finding(s)</span>
          ${nerBadge}
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:0.5rem;">
          ${onAskAi ? '<button class="btn-secondary" id="btn-priv-ask">Ask AI Assistant</button>' : ""}
          ${onDownloadReport ? '<button class="btn-primary" id="btn-priv-pdf">Download PDF Report</button>' : ""}
        </div>
      </div>
      <h3 style="font-size:1rem;margin-bottom:.5rem;">Highlighted text</h3>
      <div class="pii-box">${html || "Nothing to show."}</div>
      <h3 style="font-size:1rem;margin:1.1rem 0 .5rem;">Findings by category</h3>
      ${rows ? `<table class="data-table"><tr><th>Category</th><th>Count</th><th>Masked examples</th></tr>${rows}</table>` : "<p style='color:var(--text-secondary)'>No personal data detected.</p>"}
      <div style="display:flex;flex-wrap:wrap;gap:.6rem;margin-top:1.1rem;">
        <button class="btn-primary" id="btn-redact">Redact / Mask</button>
      </div>
      <div id="redact-out" class="hidden" style="margin-top:1rem;">
        <div style="display:flex;gap:.5rem;margin-bottom:.5rem;">
          <button class="btn-secondary" id="btn-redact-copy">Copy</button>
          <button class="btn-secondary" id="btn-redact-download">Download .txt</button>
          <label style="font-size:.85rem;color:var(--text-secondary);align-self:center;"><input type="checkbox" id="redact-mask" /> Partial mask (keep last 4) instead of labels</label>
        </div>
        <div class="pii-box" id="redact-text"></div>
      </div>
      <div class="disclaimer-box">${escapeHtml(data.notice)} Detection is pattern-based and may miss or over-flag items; review before sharing.</div>
    </div>`;
  const out = container.querySelector("#redact-out");
  const box = container.querySelector("#redact-text");
  const maskBox = container.querySelector("#redact-mask");
  const buildMasked = () => {
    let r = "", c = 0;
    for (const f of data.findings) {
      r += text.slice(c, f.start);
      if (maskBox.checked) {
        const keep = ["CREDIT_CARD", "CNIC", "PHONE", "IBAN"].includes(f.category) ? 4 : 0;
        const head = f.text.slice(0, f.text.length - keep).replace(/[A-Za-z0-9]/g, "*");
        r += head + (keep ? f.text.slice(-keep) : "");
      } else r += `[${f.category}]`;
      c = f.end;
    }
    return r + text.slice(c);
  };
  container.querySelector("#btn-redact")?.addEventListener("click", () => {
    box.textContent = buildMasked();
    out.classList.remove("hidden");
  });
  maskBox?.addEventListener("change", () => { box.textContent = buildMasked(); });
  container.querySelector("#btn-redact-copy")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(box.textContent);
      showToast("Redacted text copied.");
    } catch {
      const range = document.createRange();
      range.selectNodeContents(box);
      const sel = window.getSelection();
      sel?.removeAllRanges();
      sel?.addRange(range);
      document.execCommand("copy");
      showToast("Redacted text copied.");
    }
  });
  container.querySelector("#btn-redact-download")?.addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([box.textContent], { type: "text/plain" }));
    const a = document.createElement("a");
    a.href = url; a.download = "redacted.txt"; a.click();
    URL.revokeObjectURL(url);
  });
  container.querySelector("#btn-priv-ask")?.addEventListener("click", () => onAskAi?.(data));
  container.querySelector("#btn-priv-pdf")?.addEventListener("click", () => onDownloadReport?.(data));
}

export function renderPdfResult(container, data, onAskAi, onDownloadReport) {
  if (!container) return;
  const badgeCls = getBadgeClass(data.ai_probability);
  const cell = (v) => (v === null || v === undefined ? "–" : `<span class="badge ${getBadgeClass(v)}">${v}%</span>`);
  const rows = data.pages.map((p) => `<tr><td>${p.page}</td><td>${p.words}</td><td>${cell(p.text_ai)}</td><td>${p.images}</td><td>${cell(p.image_ai)}</td><td style="color:var(--text-secondary)">${escapeHtml(p.note)}</td></tr>`).join("");
  const reasons = (data.reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
  container.innerHTML = `
    <div class="glass-card" style="margin-top:1.25rem;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:.75rem;margin-bottom:1rem;">
        <div style="display:flex;flex-wrap:wrap;gap:.6rem;align-items:center;">
          <span class="badge ${badgeCls}">${escapeHtml(data.verdict)}</span>
          <span class="badge badge-blue">Confidence: ${data.confidence}%</span>
          <span class="badge badge-blue">${data.pages_analysed}/${data.total_pages} pages</span>
        </div>
        <div style="display:flex;gap:.5rem;">
          <button class="btn-secondary" id="btn-pdf-ask">Ask AI Assistant</button>
          <button class="btn-primary" id="btn-pdf-report">Download PDF Report</button>
        </div>
      </div>
      <div class="grid-2" style="align-items:center;">
        <div><div id="pdf-gauge-mount"></div>
          <div style="text-align:center;margin-top:.6rem;font-size:.88rem;"><strong style="color:#ef4444">${data.ai_probability}%</strong> AI · <strong style="color:#10b981">${data.real_probability}%</strong> Real</div></div>
        <div style="height:220px;"><canvas id="pdf-signal-chart"></canvas></div>
      </div>
      <h3 style="font-size:1rem;margin:1.25rem 0 .5rem;">Page-wise results</h3>
      <div style="overflow:auto;"><table class="data-table"><tr><th>Page</th><th>Words</th><th>Text AI</th><th>Images</th><th>Image AI</th><th>Note</th></tr>${rows}</table></div>
      <ul style="margin-top:1rem;padding-inline-start:1.25rem;color:var(--text-secondary);font-size:.92rem;">${reasons}</ul>
      <div class="disclaimer-box">${escapeHtml(data.disclaimer)}</div>
    </div>`;
  renderCircularGauge(container.querySelector("#pdf-gauge-mount"), data.ai_probability);
  renderSignalBarChart("pdf-signal-chart", data.signal_breakdown);
  container.querySelector("#btn-pdf-ask")?.addEventListener("click", () => onAskAi(data));
  container.querySelector("#btn-pdf-report")?.addEventListener("click", () => onDownloadReport(data));
}

export function verdictBadge(v) {
  const map = { TRUE: "badge-green", "MOSTLY TRUE": "badge-green", MISLEADING: "badge-yellow", FALSE: "badge-red", UNVERIFIED: "badge-blue" };
  return map[v] || "badge-blue";
}

function safeHref(url) {
  return /^https?:\/\//i.test(url || "") ? escapeHtml(url) : "#";
}

export function renderFactcheckResult(container, data, onAskAi, onDownloadReport) {
  if (!container) return;
  const risk = data.misinformation_risk_pct;
  const riskCls = risk >= 60 ? "badge-red" : risk >= 40 ? "badge-yellow" : "badge-green";
  const cred = data.credibility || {};
  const yn = (v) => (v === true ? "Yes" : v === false ? "No" : "Unknown");
  const claims = data.claims.map((c) => `
    <div class="claim-card">
      <div style="display:flex;flex-wrap:wrap;gap:.5rem;align-items:center;margin-bottom:.4rem;">
        <span class="badge ${verdictBadge(c.verdict)}">${escapeHtml(c.verdict)}</span>
        <span class="badge badge-blue">Confidence ${c.confidence}%</span>
      </div>
      <div dir="auto" style="font-weight:600;margin-bottom:.35rem;">${escapeHtml(c.claim)}</div>
      <div dir="auto" style="color:var(--text-secondary);font-size:.9rem;margin-bottom:.4rem;">${escapeHtml(c.explanation)}</div>
      ${c.evidence.map((e) => `<a class="src-link" href="${safeHref(e.url)}" target="_blank" rel="noopener noreferrer">${e.trusted ? "✅ " : "• "}${escapeHtml(e.title || e.url)} <span style="color:var(--text-muted)">(${escapeHtml(e.domain)})</span></a>`).join("") || '<span style="color:var(--text-muted);font-size:.84rem;">No sources retrieved.</span>'}
    </div>`).join("");
  const steps = data.how_to_verify.map((s) => `<li style="margin-bottom:.35rem;">${escapeHtml(s)}</li>`).join("");
  const sources = data.sources_used.map((s) => `<a class="src-link" href="${safeHref(s.url)}" target="_blank" rel="noopener noreferrer">${s.trusted ? "✅ " : ""}${escapeHtml(s.domain)} — ${escapeHtml(s.title || s.url)}</a>`).join("");
  const notes = (data.notes || []).map((n) => `<div class="disclaimer-box" style="margin-top:.6rem;">${escapeHtml(n)}</div>`).join("");
  const ai = data.ai_written ? `<span class="badge badge-blue">AI-written text: ${data.ai_written.ai_probability}%</span>` : "";
  container.innerHTML = `
    <div class="glass-card" style="margin-top:1.25rem;">
      <div style="display:flex;flex-wrap:wrap;gap:.6rem;align-items:center;justify-content:space-between;margin-bottom:1rem;">
        <div style="display:flex;flex-wrap:wrap;gap:.6rem;align-items:center;">
          <span class="badge ${verdictBadge(data.overall_verdict)}" style="font-size:.9rem;">Overall: ${escapeHtml(data.overall_verdict)}</span>
          <span class="badge ${riskCls}">Misinformation risk ${risk}%</span>${ai}
          ${data.cached ? '<span class="badge badge-blue">cached</span>' : ""}
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:.5rem;">
          <button class="btn-secondary" id="btn-fc-ask">Ask AI Assistant</button>
          <button class="btn-primary" id="btn-fc-pdf">Download PDF Report</button>
        </div>
      </div>
      <div class="grid-2" style="align-items:center;"><div id="fc-gauge-mount"></div>
        <div style="font-size:.9rem;color:var(--text-secondary);display:grid;gap:.35rem;">
          <strong style="color:var(--text-primary);">Credibility indicators</strong>
          ${cred.applies ? `<div>Domain: ${escapeHtml(cred.domain)} · Trusted source: ${yn(cred.trusted_source)}</div>
          <div>Domain age: ${cred.domain_age_days != null ? Math.round(cred.domain_age_days / 365 * 10) / 10 + " years" : "Unknown"}</div>
          <div>Author present: ${yn(cred.author_present)}${cred.author ? " (" + escapeHtml(cred.author) + ")" : ""}</div>` : ""}
          <div>Clickbait phrases: ${cred.clickbait_hits ?? 0} · Emotional words: ${cred.emotional_hits ?? 0}</div>
          <div>Sensational language score: ${cred.sensational_score ?? 0}/100</div>
        </div></div>
      <h3 style="font-size:1rem;margin:1.2rem 0 .6rem;">Claims checked</h3>${claims}
      <h3 style="font-size:1rem;margin:1.2rem 0 .5rem;">How to verify this yourself</h3>
      <ol style="padding-inline-start:1.3rem;color:var(--text-secondary);font-size:.92rem;">${steps}</ol>
      <h3 style="font-size:1rem;margin:1.2rem 0 .5rem;">Sources used</h3>${sources || '<p style="color:var(--text-muted);font-size:.88rem;">No sources were retrieved.</p>'}
      ${notes}<div class="disclaimer-box">${escapeHtml(data.disclaimer)}</div>
    </div>`;
  renderCircularGauge(container.querySelector("#fc-gauge-mount"), risk);
  const lbl = container.querySelector("#fc-gauge-mount .gauge-label");
  if (lbl) lbl.textContent = "Misinformation Risk";
  container.querySelector("#btn-fc-ask")?.addEventListener("click", () => onAskAi(data));
  container.querySelector("#btn-fc-pdf")?.addEventListener("click", () => onDownloadReport?.(data));
}

export function renderVideoResult(container, data, onAskAi, onDownloadReport, drawTimeline) {
  if (!container) return;
  const badgeCls = getBadgeClass(data.ai_probability);
  const reasons = (data.reasons || []).map((r) => `<li style="margin-bottom:.4rem;">${escapeHtml(r)}</li>`).join("");
  const a = data.audio || {};
  container.innerHTML = `
    <div class="glass-card" style="margin-top:1.25rem;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:.75rem;margin-bottom:1rem;">
        <div style="display:flex;flex-wrap:wrap;gap:.6rem;align-items:center;">
          <span class="badge ${badgeCls}">${escapeHtml(data.verdict)}</span>
          <span class="badge badge-blue">Confidence: ${data.confidence}%</span>
          <span class="badge badge-blue">${data.frames.length} frames · ${data.duration_sec}s</span>
          ${data.uncertain_band?.in_band ? '<span class="badge badge-yellow">In Uncertain Band (40%–60%)</span>' : ""}
        </div>
        <div style="display:flex;gap:.5rem;">
          <button class="btn-secondary" id="btn-vid-ask">Ask AI Assistant</button>
          <button class="btn-primary" id="btn-vid-pdf">Download PDF Report</button>
        </div>
      </div>
      <div class="grid-2" style="align-items:center;">
        <div><div id="vid-gauge-mount"></div>
          <div style="text-align:center;margin-top:.6rem;font-size:.88rem;"><strong style="color:#ef4444">${data.ai_probability}%</strong> AI · <strong style="color:#10b981">${data.real_probability}%</strong> Real</div></div>
        <div style="height:220px;"><canvas id="vid-signal-chart"></canvas></div>
      </div>
      <h3 style="font-size:1rem;margin:1.25rem 0 .5rem;">Per-frame timeline</h3>
      <div style="height:240px;"><canvas id="vid-timeline-chart"></canvas></div>
      <h3 style="font-size:1rem;margin:1.25rem 0 .5rem;">Key Signals & Reasoning</h3>
      <ul style="padding-inline-start:1.25rem;color:var(--text-secondary);font-size:.92rem;">${reasons}</ul>
      <div style="font-size:.84rem;color:var(--text-secondary);margin-top:.5rem;">Audio: ${a.has_audio ? "present (" + escapeHtml(a.audio_codec || "?") + ")" : "none"} · Encoder: ${escapeHtml(a.encoder || "n/a")}</div>
      <div class="disclaimer-box">${escapeHtml(data.disclaimer)}</div>
    </div>`;
  renderCircularGauge(container.querySelector("#vid-gauge-mount"), data.ai_probability);
  renderSignalBarChart("vid-signal-chart", data.signal_breakdown);
  drawTimeline("vid-timeline-chart", data.frames);
  container.querySelector("#btn-vid-ask")?.addEventListener("click", () => onAskAi(data));
  container.querySelector("#btn-vid-pdf")?.addEventListener("click", () => onDownloadReport(data));
}
