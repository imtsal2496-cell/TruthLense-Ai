/**
 * TruthLens API Client — wraps all backend endpoints cleanly.
 */
export function getApiBaseUrl() {
  const override = localStorage.getItem("truthlens_api_url");
  if (override && override.trim()) {
    return override.trim().replace(/\/+$/, "");
  }
  const configured = window.TRUTHLENS_CONFIG?.API_BASE_URL || "";
  return configured.trim().replace(/\/+$/, "");
}

async function handleResponse(res) {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) msg = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
    } catch {
      /* ignore JSON parse error */
    }
    throw new Error(msg);
  }
  return res.json();
}

export async function apiGet(path) {
  const res = await fetch(`${getApiBaseUrl()}${path}`);
  return handleResponse(res);
}

export async function apiPostJson(path, body) {
  const res = await fetch(`${getApiBaseUrl()}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return handleResponse(res);
}

export async function apiPostForm(path, formData) {
  const res = await fetch(`${getApiBaseUrl()}${path}`, {
    method: "POST",
    body: formData,
  });
  return handleResponse(res);
}

export async function apiDownloadReport(reportPayload) {
  const res = await fetch(`${getApiBaseUrl()}/api/report`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(reportPayload),
  });
  if (!res.ok) {
    throw new Error(`Report generation failed (${res.status})`);
  }
  return res.blob();
}
