#!/usr/bin/env node
"use strict";
// Actor-visible sampled worlds for bounded search. Each world starts from a
// trusted snapshot and replaces everything the searching player cannot know in
// an open-team-sheet battle: the opposing stat points, the opposing unrevealed
// back line and the simulator RNG. Opposing HP follows the searcher's observed
// fraction. The searcher's own request and knowledge are kept exactly.
const readline = require("readline");
const K = require("./selfplay_knowledge");
const {ReferenceBattle, loadEngine} = require("./selfplay_reference_env");
const {copy} = require("./selfplay_actions");
const Sim = loadEngine(process.argv[2]), worlds = new Map(), bases = new Map();

function recompute(battle, p, points, fraction) {
  p.set.evs = copy(points);
  const stats = battle.spreadModify(p.species.baseStats, p.set);
  if (p.species.maxHP) stats.hp = p.species.maxHP;
  p.baseStoredStats = stats;
  for (const key of Object.keys(p.storedStats)) p.storedStats[key] = stats[key];
  p.baseMaxhp = stats.hp; p.maxhp = stats.hp;
  if (fraction !== null) p.hp = p.fainted || fraction <= 0 ? 0 : Math.min(stats.hp, Math.max(1, Math.round(fraction * stats.hp)));
  p.updateSpeed();
}

function open(op) {
  const source = op.base === undefined ? op.snapshot : bases.get(op.base);
  if (!source) throw Error("Unknown world base snapshot");
  const w = op.world, s = copy(source), searcher = w.searcher, foe = 1 - searcher;
  if (s.mode !== "ots") throw Error("Actor-visible worlds require an open team sheet");
  s.battle.prng = w.prng;
  const env = Object.create(ReferenceBattle.prototype);
  env.Sim = Sim; env.format = s.format_id; env.restore(s);
  const battle = env.battle, side = battle.sides[foe], rosters = env.rosters[foe];
  const byId = Object.fromEntries(rosters.map(r => [r.id, r]));
  // Replace unrevealed brought members with the sampled back line, keeping slots.
  const keep = new Set(w.revealed), incoming = w.back.filter(id => !keep.has(id));
  let next = 0;
  side.pokemon.forEach((p, i) => {
    if (keep.has(p.set.name)) return;
    if (p.isActive || p.hp < p.maxhp || p.status) throw Error("World cannot replace a publicly seen member");
    const id = incoming[next++], fresh = new Sim.Pokemon(copy(byId[id].set), side);
    fresh.position = i; side.pokemon[i] = fresh;
  });
  if (next !== incoming.length) throw Error("Sampled back line does not fit the brought team");
  for (const p of side.pokemon) recompute(battle, p, w.points[p.set.name], keep.has(p.set.name) ? w.fractions[p.set.name] : null);
  // Opposing private records follow the world; nothing on the searcher's side changes.
  for (const r of rosters) {
    r.set.evs = copy(w.points[r.id]);
    const stats = battle.spreadModify(battle.dex.species.get(r.set.species).baseStats, r.set);
    r.initial_hp = stats.hp; r.initial_stats = stats;
  }
  const own = env.knowledge[foe].creatures;
  for (const p of side.pokemon) {
    const c = own[p.set.name];
    if (c?.hp?.exact) c.hp.exact = {hp: p.hp, max_hp: p.maxhp};
    if (c?.prior_appearance?.hp?.exact) c.prior_appearance.hp.exact = {hp: p.hp, max_hp: p.maxhp};
  }
  const exact = s.requests[foe], fresh = battle.getRequests("move")[foe];
  env.battle.sides[foe].activeRequest = exact && fresh ? {...exact, active: fresh.active, side: fresh.side} : exact;
  worlds.set(op.id, env);
  return {views: env.views()};
}

function run(op) {
  if (op.op === "base") { bases.set(op.key, op.snapshot); return {stored: true}; }
  if (op.op === "drop_base") { bases.delete(op.key); return {dropped: true}; }
  if (op.op === "open") { if (worlds.has(op.id)) throw Error("World id already exists"); return open(op); }
  const env = worlds.get(op.id); if (!env) throw Error("Unknown world id");
  if (op.op === "step") return env.step(op.choices);
  if (op.op === "close") { worlds.delete(op.id); return {closed: true}; }
  throw Error("Unsupported world operation");
}

readline.createInterface({input: process.stdin}).on("line", line => {
  try {
    const message = JSON.parse(line);
    if (!Array.isArray(message.operations) || message.operations.length > 256) throw Error("Batch must contain at most 256 operations");
    const results = message.operations.map(op => {
      try { return {ok: true, result: run(op)}; }
      catch (error) { if (op.id) worlds.delete(op.id); return {ok: false, error: String(error.message)}; }
    });
    process.stdout.write(JSON.stringify({results}) + "\n");
  } catch (error) { process.stdout.write(JSON.stringify({error: String(error.message)}) + "\n"); }
});
