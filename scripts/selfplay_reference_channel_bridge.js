#!/usr/bin/env node
"use strict";
// Local JSONL batch transport extending selfplay_reference_bridge.js with a strictly
// player-scoped channel read (op: "player_channel") for native slot-aware policies.
const path = require("path");
const readline = require("readline");
const {ReferenceBattle, loadEngine} = require("./selfplay_reference_env");
const {command} = require("./selfplay_actions");

const root = path.resolve(process.argv[2]);
const Sim = loadEngine(root);
const {extractChannelMessages} = require(path.join(root, "dist/sim/battle"));
const envs = new Map();

function playerChannel(env, side, cursor) {
  if (side !== 0 && side !== 1) throw Error("Invalid player side");
  if (!Number.isInteger(cursor) || cursor < 0 || cursor > env.battle.log.length) {
    throw Error("Invalid log cursor");
  }
  const visible = extractChannelMessages(env.battle.log.slice(cursor).join("\n"), [side + 1]);
  const view = env.view(side);
  const req = view.request;
  let commands = [];
  if (req.requires_action) {
    const choices = req.phase === "preview"
      ? req.preview_orders.map(order => ({decision_id: req.decision_id, order}))
      : req.legal_pairs.map(codes => ({decision_id: req.decision_id, codes}));
    commands = choices.map(choice => command(env, side, req, choice));
  }
  return {
    lines: visible[side + 1] || [],
    next_cursor: env.battle.log.length,
    request: env.battle.sides[side].activeRequest,
    commands,
    own_team: cursor === 0 ? Sim.Teams.pack(env.rosters[side].map(mon => mon.set)) : null,
  };
}

function run(op) {
  if (op.op === "reset") {
    if (envs.has(op.id)) throw Error("Environment id already exists");
    const env = new ReferenceBattle(Sim, op.config);
    envs.set(op.id, env);
    return {views: env.views()};
  }
  const env = envs.get(op.id);
  if (!env) throw Error("Unknown environment id");
  if (op.op === "view") return env.view(op.side);
  if (op.op === "player_channel") return playerChannel(env, op.side, op.cursor);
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
    if (!Array.isArray(message.operations) || message.operations.length > 64) {
      throw Error("Batch must contain at most 64 operations");
    }
    const results = message.operations.map(op => {
      try { return {ok: true, result: run(op)}; }
      catch (error) { return {ok: false, error: String(error.message)}; }
    });
    process.stdout.write(JSON.stringify({results}) + "\n");
  } catch (error) {
    process.stdout.write(JSON.stringify({error: String(error.message)}) + "\n");
  }
});
