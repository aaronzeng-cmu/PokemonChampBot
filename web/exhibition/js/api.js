// HTTP client for the exhibition API. Same origin by default; a static front end hosted elsewhere sets
// window.EXHIBITION_API_BASE in its own page (deploy-time config); file:// pages talk to the local server.
// There is deliberately no URL parameter for this: a crafted link could otherwise send a saved player
// token, and the page would render that server's text.
export const API_BASE = String(
  window.EXHIBITION_API_BASE || (location.protocol === "file:" ? "http://127.0.0.1:8787" : ""),
).replace(/\/$/, "");

export class ApiError extends Error {
  constructor(code, message, status = 0, retryAfter = null) {
    super(message || code);
    this.code = code;
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

let playerToken = null;
export const setPlayerToken = (tok) => { playerToken = tok || null; };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * Raw request: returns { status, data, headers }. Throws ApiError for network failures and HTTP errors.
 * Retries `server_busy` (503) up to 3 times, honouring Retry-After; `onBusy` is called before each wait.
 */
export async function request(path, { method = "GET", body, headers = {}, onBusy, retries = 3 } = {}) {
  const h = { ...headers };
  if (body !== undefined) h["Content-Type"] = "application/json";
  if (playerToken && !h["X-Player-Token"]) h["X-Player-Token"] = playerToken; // an explicit token wins
  for (let attempt = 0; ; attempt++) {
    let res;
    try {
      res = await fetch(`${API_BASE}${path}`, { method, headers: h, body: body !== undefined ? JSON.stringify(body) : undefined });
    } catch (err) {
      throw new ApiError("unreachable", String(err && err.message ? err.message : err));
    }
    const retryAfter = Number(res.headers.get("Retry-After")) || null;
    let data = null;
    if (res.status !== 204 && res.status !== 304) {
      const text = await res.text();
      try { data = text ? JSON.parse(text) : null; } catch { data = text; }
    }
    if (res.status === 503 && data && data.code === "server_busy" && attempt < retries) {
      if (onBusy) onBusy(retryAfter || 2);
      await sleep(1000 * (retryAfter || 2));
      continue;
    }
    if (!res.ok && res.status !== 304) {
      const code = (data && data.code) || (res.status === 404 ? "not_found" : res.status === 403 ? "invalid_token" : res.status >= 500 ? "server_error" : "bad_request");
      throw new ApiError(code, data && data.error, res.status, retryAfter);
    }
    return { status: res.status, data, headers: res.headers };
  }
}

export async function api(path, opts) {
  return (await request(path, opts)).data;
}

export const replayUrl = (battleId) => `${API_BASE}/api/battles/${encodeURIComponent(battleId)}/replay`;
