/**
 * TruthLens Main Application Controller (Phase 1 baseline + multi-section wiring).
 */
import { apiDownloadReport, apiGet, apiPostForm, apiPostJson } from "./api.js";
import { renderVideoTimelineChart } from "./charts.js";
import { getCurrentLanguage, loadLanguage } from "./i18n.js";
import {
  clearHistory,
  escapeHtml,
  getHistory,
  renderTextResult,
  renderImageResult,
  renderPdfResult,
  renderPrivacyResult,
  renderFactcheckResult,
  renderVideoResult,
  saveToHistory,
  setProgressState,
  showToast,
} from "./ui.js";

const state = {
  lastResult: null,
  activeSection: "dashboard",
  activeDetectorTab: "text",
};

const SAMPLE_TEXT =
  "Moreover, in today's rapidly evolving digital landscape, artificial intelligence plays a pivotal role in reshaping communication across industries. Furthermore, it is important to note that automated text generation offers comprehensive efficiency gains while raising critical transparency questions. Consequently, establishing robust verification mechanisms remains of paramount importance for modern institutions.";

function setActiveSection(section) {
  state.activeSection = section;
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.section === section);
  });
  document.querySelectorAll(".view-section").forEach((panel) => {
    panel.classList.toggle("hidden", panel.id !== `view-${section}`);
  });
  document.getElementById("sidebar")?.classList.remove("open");
  if (section === "history") renderHistoryList();
  if (section === "assistant") {
    const lbl = document.getElementById("chat-context-label");
    const r = state.lastResult;
    if (lbl && r) lbl.textContent = `Attached result: ${r.modality} — ${r.verdict || r.overall_verdict || r.risk_level || ""}`;
  }
}

function setDetectorTab(tab) {
  state.activeDetectorTab = tab;
  document.querySelectorAll("[data-detector-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.detectorTab === tab);
  });
  document.querySelectorAll(".detector-panel").forEach((p) => {
    p.classList.toggle("hidden", p.id !== `panel-${tab}`);
  });
}

async function handleTextAnalyze(textOverride = null) {
  const inputEl = document.getElementById("text-input");
  const text = (textOverride ?? inputEl?.value ?? "").trim();
  if (text.length < 10) {
    showToast("Please enter at least 10 characters of text.");
    return;
  }
  const btn = document.getElementById("btn-analyze-text");
  if (btn) btn.disabled = true;
  setProgressState("text-progress", true, 40, "Running RoBERTa, Perplexity & Stylometry analysis...");

  try {
    const result = await apiPostJson("/api/text", {
      text,
      language: "auto",
      explain_language: getCurrentLanguage(),
    });
    setProgressState("text-progress", true, 100, "Complete!");
    setTimeout(() => setProgressState("text-progress", false), 300);

    state.lastResult = result;
    saveToHistory({ ...result, preview: text.slice(0, 90) });

    const mount = document.getElementById("text-result-mount");
    renderTextResult(mount, result, handleOpenAssistantWithResult, handleDownloadReport);
    showToast("Text analysis completed.");
  } catch (err) {
    setProgressState("text-progress", false);
    showToast(err.message || "Analysis failed.");
  } finally {
    if (btn) btn.disabled = false;
  }
}

let selectedImageFile = null;

function setImageFile(file) {
  selectedImageFile = file;
  const label = document.getElementById("image-file-name");
  if (label) label.textContent = file ? `Selected: ${file.name}` : "";
}

async function handleImageAnalyze() {
  if (!selectedImageFile) {
    showToast("Please choose an image first.");
    return;
  }
  const btn = document.getElementById("btn-analyze-image");
  if (btn) btn.disabled = true;
  setProgressState("image-progress", true, 35, "Running classifier, patch grid, ELA, metadata & FFT...");
  try {
    const form = new FormData();
    form.append("file", selectedImageFile);
    const result = await apiPostForm("/api/image", form);
    setProgressState("image-progress", false);
    state.lastResult = result;
    // Keep history light: drop the large base64 images
    const { heatmap_png, preview_jpeg, ...light } = result;
    saveToHistory({ ...light, preview: selectedImageFile.name });
    renderImageResult(document.getElementById("image-result-mount"), result, handleOpenAssistantWithResult, handleDownloadReport);
    showToast("Image analysis completed.");
  } catch (err) {
    setProgressState("image-progress", false);
    showToast(err.message || "Image analysis failed.");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function wireImagePanel() {
  const zone = document.getElementById("image-dropzone");
  const input = document.getElementById("image-file-input");
  if (!zone || !input) return;
  zone.addEventListener("click", () => input.click());
  input.addEventListener("change", () => setImageFile(input.files?.[0] || null));
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag-over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    setImageFile(e.dataTransfer?.files?.[0] || null);
  });
  document.getElementById("btn-analyze-image")?.addEventListener("click", handleImageAnalyze);
}

let selectedPdfFile = null;

function setPdfFile(file) {
  selectedPdfFile = file;
  const label = document.getElementById("pdf-file-name");
  if (label) label.textContent = file ? `Selected: ${file.name}` : "";
}

async function handlePdfAnalyze() {
  if (!selectedPdfFile) {
    showToast("Please choose a PDF first.");
    return;
  }
  const btn = document.getElementById("btn-analyze-pdf");
  if (btn) btn.disabled = true;
  setProgressState("pdf-progress", true, 30, "Extracting pages... analysing text and embedded images...");
  try {
    const form = new FormData();
    form.append("file", selectedPdfFile);
    const result = await apiPostForm("/api/pdf", form);
    setProgressState("pdf-progress", false);
    state.lastResult = result;
    saveToHistory({ ...result, preview: selectedPdfFile.name });
    renderPdfResult(document.getElementById("pdf-result-mount"), result, handleOpenAssistantWithResult, handleDownloadReport);
    showToast("PDF analysis completed.");
  } catch (err) {
    setProgressState("pdf-progress", false);
    showToast(err.message || "PDF analysis failed.");
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function handlePrivacyScan() {
  const text = document.getElementById("privacy-input")?.value.trim();
  const file = document.getElementById("privacy-file-input")?.files?.[0];
  if (!text && !file) {
    showToast("Paste text or choose a file to scan.");
    return;
  }
  const btn = document.getElementById("btn-scan-privacy");
  if (btn) btn.disabled = true;
  setProgressState("privacy-progress", true, 45, "Scanning for personal data...");
  try {
    let result;
    if (file) {
      const form = new FormData();
      form.append("file", file);
      result = await apiPostForm("/api/privacy", form);
    } else {
      result = await apiPostJson("/api/privacy", { text });
    }
    setProgressState("privacy-progress", false);
    state.lastResult = result;
    // History stores only counts, never the user's content
    saveToHistory({
      modality: "privacy", verdict: `Privacy risk: ${result.risk_level}`,
      risk_score: result.risk_score, risk_level: result.risk_level,
      total_findings: result.total_findings, preview: `${result.total_findings} finding(s)`,
    });
    renderPrivacyResult(document.getElementById("privacy-result-mount"), result, handleDownloadReport);
  } catch (err) {
    setProgressState("privacy-progress", false);
    showToast(err.message || "Privacy scan failed.");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function wirePdfAndPrivacy() {
  const zone = document.getElementById("pdf-dropzone");
  const input = document.getElementById("pdf-file-input");
  if (zone && input) {
    zone.addEventListener("click", () => input.click());
    input.addEventListener("change", () => setPdfFile(input.files?.[0] || null));
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag-over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drag-over");
      setPdfFile(e.dataTransfer?.files?.[0] || null);
    });
  }
  document.getElementById("btn-analyze-pdf")?.addEventListener("click", handlePdfAnalyze);
  document.getElementById("btn-scan-privacy")?.addEventListener("click", handlePrivacyScan);
}

async function handleFactcheck() {
  const url = document.getElementById("fc-url")?.value.trim();
  const text = document.getElementById("fc-text")?.value.trim();
  if (!url && !text) {
    showToast("Enter a claim, article text, or URL.");
    return;
  }
  const btn = document.getElementById("btn-factcheck");
  if (btn) btn.disabled = true;
  setProgressState("fc-progress", true, 20, "Extracting claims... searching trusted sources... comparing evidence...");
  try {
    const result = await apiPostJson("/api/factcheck", { url: url || null, text: text || null, explain_language: getCurrentLanguage() });
    setProgressState("fc-progress", false);
    state.lastResult = result;
    saveToHistory({ ...result, preview: (url || text).slice(0, 90) });
    renderFactcheckResult(document.getElementById("fc-result-mount"), result, handleOpenAssistantWithResult, handleDownloadReport);
  } catch (err) {
    setProgressState("fc-progress", false);
    showToast(err.message || "Fact-check failed.");
  } finally {
    if (btn) btn.disabled = false;
  }
}

const chatHistory = [];

function appendChat(role, content) {
  const log = document.getElementById("chat-log");
  if (!log) return;
  const el = document.createElement("div");
  el.className = `msg ${role === "user" ? "msg-user" : "msg-bot"}`;
  el.textContent = content; // textContent: never render model output as HTML
  el.dir = "auto";
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
}

function slimContext(result) {
  if (!result) return null;
  const drop = new Set(["heatmap_png", "preview_jpeg", "scanned_text", "redacted_text", "sentences", "findings"]);
  return Object.fromEntries(Object.entries(result).filter(([k]) => !drop.has(k)));
}

async function sendChat(message) {
  const input = document.getElementById("chat-input");
  const msg = (message ?? input?.value ?? "").trim();
  if (!msg) return;
  if (input) input.value = "";
  appendChat("user", msg);
  const btn = document.getElementById("btn-chat-send");
  if (btn) btn.disabled = true;
  try {
    const res = await apiPostJson("/api/chat", {
      message: msg, context: slimContext(state.lastResult), history: chatHistory.slice(-8), language: "auto",
    });
    chatHistory.push({ role: "user", content: msg }, { role: "assistant", content: res.reply });
    appendChat("bot", res.reply);
  } catch (err) {
    appendChat("bot", `⚠️ ${err.message || "Assistant unavailable."}`);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function wireFactcheckAndChat() {
  document.getElementById("btn-factcheck")?.addEventListener("click", handleFactcheck);
  document.getElementById("btn-chat-send")?.addEventListener("click", () => sendChat());
  document.getElementById("chat-input")?.addEventListener("keydown", (e) => { if (e.key === "Enter") sendChat(); });
  document.querySelectorAll(".chat-chip").forEach((b) => b.addEventListener("click", () => sendChat(b.textContent)));
}

let selectedVideoFile = null;

function setVideoFile(file) {
  selectedVideoFile = file;
  const label = document.getElementById("video-file-name");
  if (label) label.textContent = file ? `Selected: ${file.name}` : "";
}

async function handleVideoAnalyze() {
  if (!selectedVideoFile) {
    showToast("Please choose a video first.");
    return;
  }
  const btn = document.getElementById("btn-analyze-video");
  if (btn) btn.disabled = true;
  setProgressState("video-progress", true, 5, "Uploading video...");
  try {
    const form = new FormData();
    form.append("file", selectedVideoFile);
    const { job_id } = await apiPostForm("/api/video", form);
    let job;
    for (let i = 0; i < 600; i++) {
      job = await apiGet(`/api/job/${job_id}`);
      setProgressState("video-progress", true, Math.max(8, job.progress), `${job.stage}...`);
      if (job.status === "done" || job.status === "error") break;
      await new Promise((r) => setTimeout(r, 1000));
    }
    setProgressState("video-progress", false);
    if (job.status !== "done") throw new Error(job.error || "Video analysis timed out.");
    state.lastResult = job.result;
    saveToHistory({ ...job.result, preview: selectedVideoFile.name });
    renderVideoResult(document.getElementById("video-result-mount"), job.result, handleOpenAssistantWithResult, handleDownloadReport, renderVideoTimelineChart);
    showToast("Video analysis completed.");
  } catch (err) {
    setProgressState("video-progress", false);
    showToast(err.message || "Video analysis failed.");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function wireVideoPanel() {
  const zone = document.getElementById("video-dropzone");
  const input = document.getElementById("video-file-input");
  if (zone && input) {
    zone.addEventListener("click", () => input.click());
    input.addEventListener("change", () => setVideoFile(input.files?.[0] || null));
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag-over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drag-over");
      setVideoFile(e.dataTransfer?.files?.[0] || null);
    });
  }
  document.getElementById("btn-analyze-video")?.addEventListener("click", handleVideoAnalyze);
}

function handleOpenAssistantWithResult(result) {
  state.lastResult = result;
  const lbl = document.getElementById("chat-context-label");
  if (lbl) lbl.textContent = `Attached result: ${result.modality} — ${result.verdict || result.overall_verdict || result.risk_level || ""}`;
  setActiveSection("assistant");
  showToast("Result attached to AI Assistant context.");
}

async function handleDownloadReport(result) {
  try {
    const blob = await apiDownloadReport({ result });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `truthlens-report-${Date.now()}.pdf`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("PDF report downloaded.");
  } catch (err) {
    showToast(err.message || "PDF report endpoint not active yet.");
  }
}

function renderHistoryList() {
  const listEl = document.getElementById("history-list-mount");
  if (!listEl) return;
  const items = getHistory();
  if (!items.length) {
    listEl.innerHTML = `<p style="color:var(--text-muted);">No analyses saved in browser history yet.</p>`;
    return;
  }
  listEl.innerHTML = items
    .map(
      (item) => `
      <div class="glass-card" style="padding:1rem;margin-bottom:0.75rem;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:1rem;">
        <div style="flex:1;min-width:0;word-break:break-word;">
          <div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;margin-bottom:0.25rem;">
            <span class="badge badge-blue">${escapeHtml(item.modality?.toUpperCase())}</span>
            <strong>${escapeHtml(item.verdict)}</strong>
            ${item.score !== null ? `<span class="badge badge-yellow">${item.score}%</span>` : ""}
          </div>
          <div style="font-size:0.82rem;color:var(--text-secondary);">${escapeHtml(item.preview || "Media / Document scan")}</div>
          <div style="font-size:0.74rem;color:var(--text-muted);">${new Date(item.timestamp).toLocaleString()}</div>
        </div>
        <button class="btn-secondary" data-history-open="${escapeHtml(item.id)}">View</button>
      </div>
    `
    )
    .join("");

  listEl.querySelectorAll("[data-history-open]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const found = items.find((x) => x.id === btn.dataset.historyOpen);
      if (!found?.payload) return;
      state.lastResult = found.payload;
      if (found.modality === "text") {
        setActiveSection("detector");
        setDetectorTab("text");
        renderTextResult(
          document.getElementById("text-result-mount"),
          found.payload,
          handleOpenAssistantWithResult,
          handleDownloadReport
        );
      } else if (found.modality === "pdf") {
        setActiveSection("detector");
        setDetectorTab("pdf");
        renderPdfResult(
          document.getElementById("pdf-result-mount"),
          found.payload,
          handleOpenAssistantWithResult,
          handleDownloadReport
        );
      } else if (found.modality === "video") {
        setActiveSection("detector");
        setDetectorTab("video");
        renderVideoResult(
          document.getElementById("video-result-mount"),
          found.payload,
          handleOpenAssistantWithResult,
          handleDownloadReport,
          renderVideoTimelineChart
        );
      } else if (found.modality === "factcheck") {
        setActiveSection("factcheck");
        renderFactcheckResult(
          document.getElementById("fc-result-mount"),
          found.payload,
          handleOpenAssistantWithResult,
          handleDownloadReport
        );
      } else if (found.modality === "image") {
        setActiveSection("detector");
        setDetectorTab("image");
        showToast(
          `Image summary (${found.verdict}, ${found.score ?? "?"}%) attached to AI Assistant; raw image previews are not stored in browser history.`
        );
      } else if (found.modality === "privacy") {
        setActiveSection("privacy");
        showToast(
          `Privacy summary (${found.verdict}) attached to AI Assistant; raw PII text is never stored in browser history.`
        );
      }
    });
  });
}

function wireHeroDropzone() {
  const zone = document.getElementById("hero-dropzone");
  const fileInput = document.getElementById("hero-file-input");
  if (!zone || !fileInput) return;

  const routeFile = async (file) => {
    if (!file) return;
    const name = file.name.toLowerCase();
    if (name.endsWith(".txt") || name.endsWith(".md")) {
      const content = await file.text();
      setActiveSection("detector");
      setDetectorTab("text");
      const textBox = document.getElementById("text-input");
      if (textBox) textBox.value = content;
      handleTextAnalyze(content);
    } else if (/\.(png|jpe?g|webp|bmp)$/.test(name)) {
      setActiveSection("detector");
      setDetectorTab("image");
      setImageFile(file);
      handleImageAnalyze();
    } else if (name.endsWith(".pdf")) {
      setActiveSection("detector");
      setDetectorTab("pdf");
      setPdfFile(file);
      handlePdfAnalyze();
    } else if (/\.(mp4|mov|avi|mkv|webm)$/.test(name)) {
      setActiveSection("detector");
      setDetectorTab("video");
      setVideoFile(file);
      handleVideoAnalyze();
    } else {
      showToast("Unsupported file format.");
    }
  };

  zone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => routeFile(fileInput.files?.[0]));
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("drag-over");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    routeFile(e.dataTransfer?.files?.[0]);
  });
}

async function checkBackendHealth() {
  const pill = document.getElementById("backend-status-pill");
  try {
    const res = await apiGet("/api/health");
    if (pill) {
      pill.innerHTML = `<span class="status-dot"></span><span>API Online (${res.models?.device || "cpu"})</span>`;
    }
  } catch {
    if (pill) {
      pill.style.background = "var(--status-red-bg)";
      pill.style.color = "var(--status-red)";
      pill.innerHTML = `<span class="status-dot"></span><span>API Offline</span>`;
    }
  }
}

function initTheme() {
  const saved = localStorage.getItem("truthlens_theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  const toggleBtn = document.getElementById("theme-toggle-btn");
  if (toggleBtn) {
    toggleBtn.textContent = saved === "dark" ? "☀️ Light" : "🌙 Dark";
    toggleBtn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("truthlens_theme", next);
      toggleBtn.textContent = next === "dark" ? "☀️ Light" : "🌙 Dark";
    });
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  initTheme();
  const langSelect = document.getElementById("lang-switcher");
  const initialLang = getCurrentLanguage();
  if (langSelect) langSelect.value = initialLang;
  await loadLanguage(initialLang);

  langSelect?.addEventListener("change", async (e) => {
    await loadLanguage(e.target.value);
    showToast(`UI language switched to ${e.target.options[e.target.selectedIndex].text}`);
  });

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => setActiveSection(btn.dataset.section));
  });

  document.querySelectorAll("[data-detector-tab]").forEach((btn) => {
    btn.addEventListener("click", () => setDetectorTab(btn.dataset.detectorTab));
  });

  document.getElementById("mobile-menu-btn")?.addEventListener("click", () => {
    document.getElementById("sidebar")?.classList.toggle("open");
  });
  document.querySelector(".main-content")?.addEventListener("click", (e) => {
    const sidebar = document.getElementById("sidebar");
    const menuBtn = document.getElementById("mobile-menu-btn");
    if (sidebar?.classList.contains("open") && !menuBtn?.contains(e.target)) {
      sidebar.classList.remove("open");
    }
  });

  document.getElementById("btn-analyze-text")?.addEventListener("click", () => handleTextAnalyze());
  document.getElementById("btn-sample-text")?.addEventListener("click", () => {
    const box = document.getElementById("text-input");
    if (box) box.value = SAMPLE_TEXT;
  });
  document.getElementById("btn-clear-text")?.addEventListener("click", () => {
    const box = document.getElementById("text-input");
    if (box) box.value = "";
    const mount = document.getElementById("text-result-mount");
    if (mount) mount.innerHTML = "";
  });

  document.getElementById("btn-quick-text")?.addEventListener("click", () => {
    const quick = document.getElementById("hero-quick-text")?.value.trim();
    if (!quick) {
      setActiveSection("detector");
      setDetectorTab("text");
      return;
    }
    if (/^https?:\/\//i.test(quick)) {
      setActiveSection("factcheck");
      const fcUrl = document.getElementById("fc-url");
      if (fcUrl) fcUrl.value = quick;
      handleFactcheck();
      return;
    }
    setActiveSection("detector");
    setDetectorTab("text");
    const box = document.getElementById("text-input");
    if (box) box.value = quick;
    handleTextAnalyze(quick);
  });

  document.getElementById("btn-clear-history")?.addEventListener("click", () => {
    clearHistory();
    renderHistoryList();
    showToast("History cleared.");
  });

  const apiOverrideInput = document.getElementById("settings-api-url");
  if (apiOverrideInput) {
    apiOverrideInput.value = localStorage.getItem("truthlens_api_url") || "";
    document.getElementById("btn-save-settings")?.addEventListener("click", () => {
      localStorage.setItem("truthlens_api_url", apiOverrideInput.value.trim());
      checkBackendHealth();
      showToast("Settings saved.");
    });
  }

  wireHeroDropzone();
  wireImagePanel();
  wirePdfAndPrivacy();
  wireFactcheckAndChat();
  wireVideoPanel();
  checkBackendHealth();
});
