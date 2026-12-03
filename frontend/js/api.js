/**
 * TruthLens API Client — wraps all backend endpoints with Render cold-start retry.
 */
export function getApiBaseUrl() {
  const override = localStorage.getItem("truthlens_api_url");
  if (override && override.trim()) {
    return override.trim().replace(/\/+$/, "");
  }
  const configured = window.TRUTHLENS_CONFIG?.API_BASE_URL || "";
  return configured.trim().replace(/\/+$/, "");
}

async function fetchWithRetry(url, options = {}, retries = 1) {
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const res = await fetch(url, options);
      if ((res.status === 502 || res.status === 503) && attempt < retries) {
        await new Promise((r) => setTimeout(r, 2500));
        continue;
      }
      return res;
    } catch (err) {
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 2500));
        continue;
      }
      throw err;
    }
  }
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

export async function apiGet(path, retries = 1) {
  const res = await fetchWithRetry(`${getApiBaseUrl()}${path}`, {}, retries);
  return handleResponse(res);
}

export async function apiPostJson(path, body) {
  const res = await fetchWithRetry(
    `${getApiBaseUrl()}${path}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    1
  );
  return handleResponse(res);
}

export async function apiPostForm(path, formData) {
  const res = await fetchWithRetry(
    `${getApiBaseUrl()}${path}`,
    {
      method: "POST",
      body: formData,
    },
    1
  );
  return handleResponse(res);
}

export async function apiDownloadReport(reportPayload) {
  const res = await fetchWithRetry(
    `${getApiBaseUrl()}/api/report`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reportPayload),
    },
    1
  );
  if (!res.ok) {
    throw new Error(`Report generation failed (${res.status})`);
  }
  return res.blob();
}
