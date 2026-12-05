import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import worker from "../src/index.js";

function fixture() {
  const reports = new Map();
  const env = {
    DB: {
      prepare(sql) {
        assert.match(sql, /INSERT OR IGNORE INTO bug_reports/);
        return {
          bind(...values) {
            return {
              async run() {
                if (!reports.has(values[0])) reports.set(values[0], values);
              },
            };
          },
        };
      },
    },
    BUG_REPORT_RATE_LIMIT: { async limit() { return { success: true }; } },
  };
  return { reports, env };
}

function request(report, overrides = {}) {
  const body = JSON.stringify(report);
  const digest = createHash("sha256").update(body).digest("hex");
  return new Request("https://helper.example/v1/bug-reports", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "idempotency-key": digest,
      ...overrides,
    },
    body,
  });
}

function report(message = "The Damage tab remained blank after switching.") {
  return {
    schema_version: 1,
    report_id: "e94815f2c7044f09843624934143a000",
    helper_version: "0.1.0",
    message,
  };
}

test("health responds without storage and unknown routes stay closed", async () => {
  assert.deepEqual(await (await worker.fetch(new Request("https://helper.example/health"), {})).json(), { status: "ok" });
  assert.equal((await worker.fetch(new Request("https://helper.example/v1/battle-logs", { method: "POST" }), {})).status, 503);
});

test("a valid report is stored once and a retry gets the same receipt", async () => {
  const { env, reports } = fixture();
  const first = await worker.fetch(request(report()), env);
  const second = await worker.fetch(request(report()), env);
  assert.equal(first.status, 200);
  assert.deepEqual(await second.json(), await first.json());
  assert.equal(reports.size, 1);
  assert.equal(reports.values().next().value[4], report().message);
});

test("bad digest, shape, size, and rate limits cannot create a report", async () => {
  const { env, reports } = fixture();
  assert.equal((await worker.fetch(request(report(), { "idempotency-key": "0".repeat(64) }), env)).status, 400);
  assert.equal((await worker.fetch(request({ ...report(), message: "short" }), env)).status, 400);
  assert.equal((await worker.fetch(request({ ...report(), extra: "unexpected" }), env)).status, 400);
  assert.equal((await worker.fetch(request(report("x".repeat(4001))), env)).status, 400);
  const huge = { ...report(), message: "x".repeat(25000) };
  assert.equal((await worker.fetch(request(huge), env)).status, 413);
  env.BUG_REPORT_RATE_LIMIT = { async limit() { return { success: false }; } };
  assert.equal((await worker.fetch(request(report()), env)).status, 429);
  assert.equal(reports.size, 0);
});

test("storage failure never sends a success receipt", async () => {
  const { env } = fixture();
  env.DB.prepare = () => ({ bind: () => ({ run: async () => { throw new Error("database unavailable"); } }) });
  const response = await worker.fetch(request(report()), env);
  assert.equal(response.status, 503);
  assert.equal((await response.json()).receipt_id, undefined);
});

test("scheduled cleanup removes reports older than 30 days", async () => {
  const calls = [];
  const env = { DB: { prepare(sql) {
    return { bind(cutoff) {
      return { async run() { calls.push({ sql, cutoff }); } };
    } };
  } } };
  await worker.scheduled({}, env);
  assert.match(calls[0].sql, /DELETE FROM bug_reports/);
  assert.match(calls[1].sql, /DELETE FROM battle_logs/);
  const bugAge = (Date.now() - Date.parse(calls[0].cutoff)) / (24 * 60 * 60 * 1000);
  const logAge = (Date.now() - Date.parse(calls[1].cutoff)) / (24 * 60 * 60 * 1000);
  assert.ok(bugAge >= 30 && bugAge < 30.01);
  assert.ok(logAge >= 7 && logAge < 7.01);
});
