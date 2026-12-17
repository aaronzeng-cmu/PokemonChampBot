import assert from "node:assert/strict";
import { createHash, randomUUID } from "node:crypto";

const base = process.env.HELPER_API_BASE_URL || "http://127.0.0.1:8787";
const health = await fetch(`${base}/health`);
assert.equal(health.status, 200);

const body = JSON.stringify({
  schema_version: 1,
  report_id: randomUUID().replaceAll("-", ""),
  helper_version: "local-smoke",
  message: "Staging smoke test: verify bug report storage and retry.",
});
const digest = createHash("sha256").update(body).digest("hex");
const submit = () => fetch(`${base}/v1/bug-reports`, {
  method: "POST",
  headers: { "content-type": "application/json", "idempotency-key": digest },
  body,
});
const first = await submit();
const second = await submit();
assert.equal(first.status, 200);
assert.equal(second.status, 200);
const firstReceipt = await first.json();
assert.deepEqual(firstReceipt, await second.json());
assert.equal(firstReceipt.schema_version, 1);
assert.match(firstReceipt.receipt_id, /^bug-[a-f0-9]{32}$/);
process.stdout.write(`Health and duplicate bug report passed; receipt ${firstReceipt.receipt_id}\n`);
