import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { gzipSync } from "node:zlib";
import worker from "../src/index.js";
import { validateCompressedLog } from "../src/log_upload.js";

function payload(changes = {}) {
  return {
    schema_version: 2,
    helper_version: "0.1.0a1",
    format_id: null,
    failed: false,
    redaction: "battle-text-redacted-v1",
    representation: "paired-parsed-text-v1",
    truncated: false,
    messages: [
      { human: "Pikachu used Thunderbolt!", machine: "|move|p1:Pikachu|Thunderbolt" },
      { human: "[player] sent out Milotic!", machine: "|switch|p1|Milotic" },
    ],
    ...changes,
  };
}

function bodyFor(changes = {}) {
  return gzipSync(JSON.stringify(payload(changes)), { mtime: 0 });
}

function request(bytes, headers = {}) {
  const digest = createHash("sha256").update(bytes).digest("hex");
  return new Request("https://helper.example/v1/battle-logs", {
    method: "POST",
    headers: {
      "content-type": "application/json", "content-encoding": "gzip",
      "idempotency-key": digest, ...headers,
    },
    body: bytes,
  });
}

function fixture() {
  const rows = new Map();
  const objects = new Map();
  const env = {
    ENABLE_BATTLE_LOGS: "true",
    LOG_UPLOAD_RATE_LIMIT: { async limit() { return { success: true }; } },
    DB: { prepare(sql) {
      return { bind(...values) {
        return {
          async first() { return rows.get(values[0]) || null; },
          async run() {
            assert.match(sql, /INSERT OR IGNORE INTO battle_logs/);
            if (!rows.has(values[0])) rows.set(values[0], { receipt_id: values[1] });
          },
        };
      } };
    } },
    LOG_BUCKET: { async put(key, bytes) { objects.set(key, bytes); } },
  };
  return { env, rows, objects };
}

test("paired battle text is stored canonically and retries get the same receipt", async () => {
  const { env, rows, objects } = fixture();
  const bytes = bodyFor();
  const first = await worker.fetch(request(bytes), env);
  const second = await worker.fetch(request(bytes), env);
  assert.equal(first.status, 200);
  assert.deepEqual(await first.json(), await second.json());
  assert.equal(rows.size, 1);
  assert.equal(objects.size, 1);
  assert.match([...objects.keys()][0], /^battle-logs\/v2\/[a-f0-9]{64}\.json$/);
  assert.deepEqual(JSON.parse(new TextDecoder().decode([...objects.values()][0])), payload());
  const details = await validateCompressedLog(bytes);
  assert.equal(details.count, 2);
  assert.equal(details.expanded, Buffer.byteLength(JSON.stringify(payload())));
});

test("unreviewed fields, old schema, obvious identifiers, and oversize input are rejected", async () => {
  const { env, rows, objects } = fixture();
  const cases = [
    [bodyFor({ redaction: "none" }), {}, 400],
    [bodyFor({ extra: "private file" }), {}, 400],
    [bodyFor({ schema_version: 1 }), {}, 400],
    [bodyFor({ messages: [{ human: "aaron@example.com", machine: null }] }), {}, 400],
    [bodyFor({ messages: [{ human: "Pikachu used Thunderbolt!", machine: "C:/private" }] }), {}, 400],
    [bodyFor({ messages: [] }), {}, 400],
    [bodyFor(), { "idempotency-key": "0".repeat(64) }, 400],
    [Buffer.from("not gzip"), {}, 400],
    [bodyFor(), { "content-encoding": "identity" }, 415],
    [gzipSync("x".repeat(70 * 1024)), {}, 413],
    [Buffer.alloc(8 * 1024 + 1), {}, 413],
  ];
  for (const [bytes, headers, status] of cases) {
    const response = await worker.fetch(request(bytes, headers), env);
    assert.equal(response.status, status);
  }
  assert.equal(rows.size, 0);
  assert.equal(objects.size, 0);
});

test("canonical storage drops overridden duplicate JSON values", async () => {
  const { env, objects } = fixture();
  const text = JSON.stringify(payload()).replace(
    '"human":"Pikachu used Thunderbolt!"',
    '"human":"aaron@example.com","human":"Pikachu used Thunderbolt!"',
  );
  const response = await worker.fetch(request(gzipSync(text)), env);
  assert.equal(response.status, 200);
  assert.doesNotMatch(new TextDecoder().decode([...objects.values()][0]), /aaron@example.com/);
});

test("storage failure does not acknowledge an upload", async () => {
  const { env } = fixture();
  env.LOG_BUCKET.put = async () => { throw new Error("R2 unavailable"); };
  const response = await worker.fetch(request(bodyFor()), env);
  assert.equal(response.status, 503);
  assert.equal((await response.json()).receipt_id, undefined);
});
