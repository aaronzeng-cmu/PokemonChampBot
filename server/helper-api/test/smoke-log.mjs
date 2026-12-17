import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";

const base = process.env.HELPER_API_BASE_URL || "http://127.0.0.1:8787";
const count = Number(process.env.HELPER_SMOKE_MESSAGE_COUNT || 1);
if (!Number.isSafeInteger(count) || count < 1 || count > 256) {
  throw new Error("HELPER_SMOKE_MESSAGE_COUNT must be between 1 and 256");
}
const payload = {
  schema_version: 2,
  helper_version: "local-smoke",
  format_id: null,
  failed: false,
  redaction: "battle-text-redacted-v1",
  representation: "paired-parsed-text-v1",
  truncated: false,
  messages: Array.from({ length: count }, (_, index) => ({
    human: count === 1 ? "Pikachu used Thunderbolt!"
      : `Pikachu used Thunderbolt! Synthetic ${index} ${createHash("sha256").update(String(index)).digest("hex").slice(0, 24)}`,
    machine: "|move|p1:Pikachu|thunderbolt",
  })),
};
const body = gzipSync(JSON.stringify(payload), { mtime: 0 });
process.stdout.write(`Synthetic entries ${count}; gzip bytes ${body.byteLength}\n`);
const digest = createHash("sha256").update(body).digest("hex");
const submit = () => fetch(`${base}/v1/battle-logs`, {
  method: "POST",
  headers: { "content-type": "application/json", "content-encoding": "gzip",
    "idempotency-key": digest },
  body,
});
const first = await submit();
const second = await submit();
if (first.status !== 200) throw new Error(`First upload failed: ${first.status} ${await first.text()}`);
if (second.status !== 200) throw new Error(`Retry failed: ${second.status} ${await second.text()}`);
const receipt = await first.json();
assert.deepEqual(receipt, await second.json());
assert.match(receipt.receipt_id, /^log-[a-f0-9]{32}$/);
process.stdout.write(`Upload and retry passed; receipt ${receipt.receipt_id}\n`);
