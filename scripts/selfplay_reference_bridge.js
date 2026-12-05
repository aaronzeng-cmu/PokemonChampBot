#!/usr/bin/env node
"use strict";
// Local JSONL batch transport; never connects to a server. Actor projection and
// trusted snapshot APIs are deliberately separate operations.
const readline = require("readline");
const {ReferenceBattle, loadEngine} = require("./selfplay_reference_env");
const Sim = loadEngine(process.argv[2]), envs = new Map();
function run(op) {
  if (op.op === "reset") {
    if (envs.has(op.id)) throw Error("Environment id already exists");
    const env = new ReferenceBattle(Sim, op.config); envs.set(op.id, env);
    return {views: env.views()};
  }
  const env = envs.get(op.id); if (!env) throw Error("Unknown environment id");
  if (op.op === "view") return env.view(op.side);
  if (op.op === "advance_until_decision") return {views: env.advance_until_decision()};
  if (op.op === "step") return env.step(op.choices);
  if (op.op === "snapshot_trusted") return env.snapshot();
  if (op.op === "metrics_trusted") return {node: process.version, memory_bytes: process.memoryUsage()};
  if (op.op === "restore_trusted") { env.restore(op.snapshot); return {views: env.views()}; }
  if (op.op === "close") { envs.delete(op.id); return {closed: true}; }
  throw Error("Unsupported bridge operation");
}
const rl = readline.createInterface({input: process.stdin});
rl.on("line", line => {
  try {
    const message = JSON.parse(line);
    if (!Array.isArray(message.operations) || message.operations.length > 64) throw Error("Batch must contain at most 64 operations");
    const results = message.operations.map(op => {
      try { return {ok: true, result: run(op)}; }
      catch (error) { return {ok: false, error: String(error.message)}; }
    });
    process.stdout.write(JSON.stringify({results}) + "\n");
  } catch (error) { process.stdout.write(JSON.stringify({error: String(error.message)}) + "\n"); }
});
