const MAX_BODY_BYTES = 24 * 1024;
const REPORT_ID = /^[a-f0-9]{32}$/i;
const SHA256 = /^[a-f0-9]{64}$/;

function json(body, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      "x-content-type-options": "nosniff",
      ...extraHeaders,
    },
  });
}

async function boundedBody(request, limit = MAX_BODY_BYTES) {
  const statedLength = request.headers.get("content-length");
  if (statedLength !== null && Number(statedLength) > limit) return null;
  if (!request.body) return new Uint8Array();
  const reader = request.body.getReader();
  const chunks = [];
  let length = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      length += value.byteLength;
      if (length > limit) {
        await reader.cancel();
        return null;
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const result = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return result;
}

export async function sha256Hex(bytes) {
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function validReport(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    && Object.keys(value).sort().join(",") === "helper_version,message,report_id,schema_version"
    && value.schema_version === 1
    && typeof value.report_id === "string" && REPORT_ID.test(value.report_id)
    && typeof value.helper_version === "string" && value.helper_version.length > 0
    && value.helper_version.length <= 64
    && typeof value.message === "string" && value.message.trim() === value.message
    && value.message.length >= 10 && value.message.length <= 4000;
}

async function handleBugReport(request, env) {
  if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json")) {
    return json({ error: "Content-Type must be application/json" }, 415);
  }
  if (request.headers.get("content-encoding") && request.headers.get("content-encoding") !== "identity") {
    return json({ error: "Compressed bug reports are unsupported" }, 415);
  }
  const key = request.headers.get("idempotency-key");
  if (!key || !SHA256.test(key)) return json({ error: "Invalid Idempotency-Key" }, 400);

  const bytes = await boundedBody(request);
  if (bytes === null) return json({ error: "Bug report exceeds 24 KiB" }, 413);
  if (await sha256Hex(bytes) !== key) return json({ error: "Idempotency-Key does not match body" }, 400);

  let report;
  try {
    report = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch {
    return json({ error: "Invalid JSON" }, 400);
  }
  if (!validReport(report)) return json({ error: "Invalid bug report" }, 400);

  // Cloudflare sets this header at its edge. Rate limiting is an abuse brake,
  // not an identity check; shared connections can share the same allowance.
  if (env.BUG_REPORT_RATE_LIMIT) {
    const client = request.headers.get("cf-connecting-ip") || "unknown";
    const outcome = await env.BUG_REPORT_RATE_LIMIT.limit({ key: `bug:${client}` });
    if (!outcome.success) return json({ error: "Too many reports; try again later" }, 429, { "retry-after": "60" });
  }

  const receipt = `bug-${key.slice(0, 32)}`;
  await env.DB.prepare(`
    INSERT OR IGNORE INTO bug_reports
      (idempotency_key, receipt_id, report_id, helper_version, message, received_at)
    VALUES (?, ?, ?, ?, ?, ?)
  `).bind(key, receipt, report.report_id, report.helper_version, report.message,
    new Date().toISOString()).run();
  return json({ schema_version: 1, receipt_id: receipt });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health" && request.method === "GET") {
      return json({ status: "ok" });
    }
    if (url.pathname === "/v1/bug-reports") {
      if (request.method !== "POST") return json({ error: "Method not allowed" }, 405, { allow: "POST" });
      try {
        return await handleBugReport(request, env);
      } catch {
        // Do not acknowledge an uncommitted report or expose database details.
        return json({ error: "Report could not be stored" }, 503);
      }
    }
    if (url.pathname === "/v1/battle-logs") {
      if (request.method !== "POST") return json({ error: "Method not allowed" }, 405, { allow: "POST" });
      if (env.ENABLE_BATTLE_LOGS !== "true") return json({ error: "Battle-log uploads are not enabled" }, 503);
      try {
        const { handleBattleLog } = await import("./log_upload.js");
        return await handleBattleLog(request, env, { boundedBody, sha256Hex, json });
      } catch {
        return json({ error: "Battle log could not be stored" }, 503);
      }
    }
    return json({ error: "Not found" }, 404);
  },
  async scheduled(_controller, env) {
    const cutoff = new Date(Date.now() - 30 * 24 * 60 * 60 * 1000).toISOString();
    await env.DB.prepare("DELETE FROM bug_reports WHERE received_at < ?").bind(cutoff).run();
    const logCutoff = new Date(Date.now() - 7 * 24 * 60 * 60 * 1000).toISOString();
    await env.DB.prepare("DELETE FROM battle_logs WHERE received_at < ?").bind(logCutoff).run();
  },
};
