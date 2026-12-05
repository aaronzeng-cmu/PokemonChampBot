const MAX_COMPRESSED_BYTES = 8 * 1024;
const MAX_EXPANDED_BYTES = 64 * 1024;
const MAX_TEXT_BYTES = 512;
const MAX_MESSAGES = 256;
const SHA256 = /^[a-f0-9]{64}$/;
const ROOT_FIELDS = ["failed", "format_id", "helper_version", "messages", "redaction",
  "representation", "schema_version", "truncated"];
const MESSAGE_FIELDS = ["human", "machine"];
const OBVIOUS_IDENTIFIER = /(?:https?:\/\/|0x[0-9a-f]{8,16}\b|\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|\b(?:\d{1,3}\.){3}\d{1,3}\b|[A-Za-z]:[\\/]|\/(?:Users|home|tmp|var|etc)\/)/i;
const encoder = new TextEncoder();

export class UploadError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.status = status;
  }
}

function hasOnlyFields(value, fields) {
  return value && typeof value === "object" && !Array.isArray(value)
    && Object.keys(value).sort().join(",") === fields.join(",");
}

function validText(value, machine = false) {
  return typeof value === "string" && value.length > 0
    && (!machine || value.startsWith("|"))
    && !/[\r\n\u0000-\u001f]/.test(value)
    && !OBVIOUS_IDENTIFIER.test(value)
    && encoder.encode(value).byteLength <= MAX_TEXT_BYTES;
}

export async function validateCompressedLog(bytes) {
  let expanded = 0;
  const chunks = [];
  try {
    const reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip")).getReader();
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        expanded += value.byteLength;
        if (expanded > MAX_EXPANDED_BYTES) {
          await reader.cancel();
          throw new UploadError("Expanded battle text exceeds 64 KiB", 413);
        }
        chunks.push(value);
      }
    } finally {
      reader.releaseLock();
    }
  } catch (error) {
    if (error instanceof UploadError) throw error;
    throw new UploadError("Invalid gzip battle text");
  }
  const raw = new Uint8Array(expanded);
  let offset = 0;
  for (const chunk of chunks) {
    raw.set(chunk, offset);
    offset += chunk.byteLength;
  }
  let envelope;
  try {
    envelope = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw));
  } catch {
    throw new UploadError("Invalid JSON battle text");
  }
  if (!hasOnlyFields(envelope, ROOT_FIELDS) || envelope.schema_version !== 2
      || typeof envelope.helper_version !== "string"
      || !/^[a-zA-Z0-9._+-]{1,64}$/.test(envelope.helper_version)
      || (envelope.format_id !== null
        && (typeof envelope.format_id !== "string"
          || !/^[a-z0-9]{1,64}$/.test(envelope.format_id)))
      || typeof envelope.failed !== "boolean"
      || envelope.redaction !== "battle-text-redacted-v1"
      || envelope.representation !== "paired-parsed-text-v1"
      || typeof envelope.truncated !== "boolean"
      || !Array.isArray(envelope.messages)
      || envelope.messages.length < 1 || envelope.messages.length > MAX_MESSAGES) {
    throw new UploadError("Invalid battle-text envelope");
  }
  for (const message of envelope.messages) {
    if (!hasOnlyFields(message, MESSAGE_FIELDS) || !validText(message.human)
        || (message.machine !== null && !validText(message.machine, true))) {
      throw new UploadError("Invalid battle-text entry");
    }
  }
  // Store a canonical copy rather than the submitted gzip bytes. This ensures
  // hidden duplicate JSON keys and other unreviewed source text are not retained.
  const canonical = encoder.encode(JSON.stringify(envelope));
  return { count: envelope.messages.length, expanded, formatId: envelope.format_id,
    failed: envelope.failed, canonical };
}

export async function handleBattleLog(request, env, { boundedBody, sha256Hex, json }) {
  if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json")) {
    return json({ error: "Content-Type must be application/json" }, 415);
  }
  if (request.headers.get("content-encoding")?.toLowerCase() !== "gzip") {
    return json({ error: "Content-Encoding must be gzip" }, 415);
  }
  const key = request.headers.get("idempotency-key");
  if (!key || !SHA256.test(key)) return json({ error: "Invalid Idempotency-Key" }, 400);

  const bytes = await boundedBody(request, MAX_COMPRESSED_BYTES);
  if (bytes === null) return json({ error: "Compressed battle text exceeds 8 KiB" }, 413);
  if (await sha256Hex(bytes) !== key) return json({ error: "Idempotency-Key does not match body" }, 400);

  if (env.LOG_UPLOAD_RATE_LIMIT) {
    const client = request.headers.get("cf-connecting-ip") || "unknown";
    const outcome = await env.LOG_UPLOAD_RATE_LIMIT.limit({ key: `log:${client}` });
    if (!outcome.success) return json({ error: "Too many uploads; try again later" }, 429, { "retry-after": "60" });
  }

  const receipt = `log-${key.slice(0, 32)}`;
  const existing = await env.DB.prepare("SELECT receipt_id FROM battle_logs WHERE idempotency_key = ?")
    .bind(key).first();
  if (existing) return json({ schema_version: 1, receipt_id: existing.receipt_id });

  let details;
  try {
    details = await validateCompressedLog(bytes);
  } catch (error) {
    if (error instanceof UploadError) return json({ error: error.message }, error.status);
    throw error;
  }

  const objectKey = `battle-logs/v2/${key}.json`;
  await env.LOG_BUCKET.put(objectKey, details.canonical, {
    httpMetadata: { contentType: "application/json" },
  });
  await env.DB.prepare(`
    INSERT OR IGNORE INTO battle_logs
      (idempotency_key, receipt_id, object_key, format_id, failed, event_count,
       compressed_bytes, expanded_bytes, received_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).bind(key, receipt, objectKey, details.formatId, details.failed ? 1 : 0,
    details.count, bytes.byteLength, details.expanded, new Date().toISOString()).run();
  return json({ schema_version: 1, receipt_id: receipt });
}
