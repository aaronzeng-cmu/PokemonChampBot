#!/usr/bin/env node
"use strict";

// Bounded local diagnostic. No server, ladder, network, or emulator connection.
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const {performance} = require("perf_hooks");
const root = path.resolve(process.argv[2]);
const input = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const out = path.resolve(process.argv[4]);
const Sim = require(path.join(root, "dist/sim"));
const hash = x => crypto.createHash("sha256").update(x).digest("hex");

function files(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, {withFileTypes: true}).flatMap(e =>
    e.isDirectory() ? files(path.join(dir, e.name)) : [path.join(dir, e.name)]);
}
function seed(n) { return [n >>> 0, 2, 3, 4]; }
function create(n, a = input.teams[0], b = input.teams[1]) {
  return new Sim.Battle({formatid: input.format_id, seed: seed(n),
    p1: {name: "diagnostic-p1", team: a.paste},
    p2: {name: "diagnostic-p2", team: b.paste}});
}
function measure(fn, count) {
  for (let i = 0; i < 4; i++) fn();
  const ms = [];
  for (let i = 0; i < count; i++) {
    const start = performance.now(); fn(); ms.push(performance.now() - start);
  }
  const sorted = [...ms].sort((a,b) => a-b);
  return {samples: count, total_ms: ms.reduce((a,b) => a+b, 0),
    median_ms: sorted[Math.floor(count / 2)],
    p95_ms: sorted[Math.min(count - 1, Math.ceil(count * .95) - 1)], raw_ms: ms};
}
const format = Sim.Dex.formats.get(input.format_id);
if (!format.exists || format.gameType !== "doubles") throw Error("Target doubles format unavailable");
const validator = new Sim.TeamValidator(input.format_id);
const teams = input.teams.map(t => {
  const parsed = Sim.Teams.import(t.paste);
  if (!parsed) throw Error(`Cannot parse ${t.id}`);
  const errors = validator.validateTeam(parsed) || [];
  // Use validator-normalized sets, while keeping original paste and errors in the report.
  t.paste = Sim.Teams.pack(parsed);
  return {id: t.id, errors, sets: parsed};
});
if (teams.some(t => t.errors.length)) {
  process.stdout.write(JSON.stringify({team_validation: teams, error: "illegal diagnostic teams"}));
  process.exit(2);
}

let battle = create(input.seeds[0]);
battle.makeChoices(); // Diagnostic scripted preview; not a learned bring-four policy.
const initialJSON = JSON.stringify(battle.toJSON());
const stateBytes = Buffer.byteLength(initialJSON);
const microbenchmarks = {
  snapshot: measure(() => battle.toJSON(), input.limits.microbenchmark_samples),
  restore_from_json: measure(() => Sim.Battle.fromJSON(JSON.parse(initialJSON)), input.limits.microbenchmark_samples),
  snapshot_json: measure(() => JSON.stringify(battle.toJSON()), input.limits.microbenchmark_samples),
  restore_then_auto_boundary: measure(() => {
    const restored = Sim.Battle.fromJSON(JSON.parse(initialJSON)); restored.makeChoices();
  }, input.limits.microbenchmark_samples),
};

const games = [];
const startGames = performance.now();
for (const game of input.diagnostic_schedule) {
  battle = create(game.seed, input.teams[game.team_indices[0]], input.teams[game.team_indices[1]]);
  let boundaries = 0, actorDecisions = 0, completedTurns = 0;
  const phases = {};
  const start = performance.now();
  while (!battle.ended && boundaries < input.limits.game_decision_cap) {
    const phase = battle.requestState;
    phases[phase] = (phases[phase] || 0) + 1;
    actorDecisions += battle.sides.filter(s => s.activeRequest && !s.activeRequest.wait).length;
    const turn = battle.turn;
    battle.makeChoices();
    if (turn >= 1 && (battle.turn > turn || battle.ended)) completedTurns++;
    boundaries++;
  }
  games.push({...game, boundaries, actor_decisions: actorDecisions,
    completed_turns: completedTurns, phases, ended: battle.ended,
    winner: battle.winner || null, censored: !battle.ended,
    elapsed_ms: performance.now() - start,
    final_snapshot_sha256: hash(JSON.stringify(battle.toJSON()).replace(/\|t:\|\d+/g, "|t:|"))});
}
const gamesMs = performance.now() - startGames;

// Rebuild only into the experiment output. Never modify the adjacent checkout.
const scopes = ["sim", "data", "lib", "config"];
const sources = scopes.flatMap(s => files(path.join(root, s)));
const ts = sources.filter(f => /\.tsx?$/.test(f) && !f.endsWith(".d.ts") && !f.includes("global"));
const rebuildDir = path.join(out, "rebuilt-dist");
const esbuild = require(path.join(root, "node_modules/esbuild"));
esbuild.buildSync({entryPoints: ts, outdir: rebuildDir, outbase: root,
  format: "cjs", tsconfig: path.join(root, "tsconfig.json"), sourcemap: true});
// Symmetric executable/JSON inventory catches stale orphan output as well as missing output.
const {compareBuild} = require("./selfplay_build_inventory");
const comparisons = compareBuild(rebuildDir, path.join(root,"dist"), root, scopes);
// Runtime closure after format loading and full diagnostic games, plus conservative source/build trees.
const formatDex = Sim.Dex.forFormat(input.format_id);
const rules = Sim.Dex.formats.getRuleTable(format);
const ruleEntries = [...rules.entries()];
const dexCounts = {species: formatDex.species.all().length, moves: formatDex.moves.all().length,
  abilities: formatDex.abilities.all().length, items: formatDex.items.all().length};
const loaded = Object.keys(require.cache).filter(f => !f.startsWith(rebuildDir) && f.startsWith(root + path.sep));
// esbuild spawns a native optional package that is not in require.cache.
loaded.push(require.resolve(`@esbuild/${process.platform}-${process.arch}/package.json`, {paths: [root]}));
const result = {
  schema_version: 1, node_version: process.version, format: {
    id: format.id, name: format.name, mod: format.mod, game_type: format.gameType,
    ruleset: format.ruleset, banlist: format.banlist, rule_table: ruleEntries,
    rule_table_sha256: hash(JSON.stringify(ruleEntries)),
    dex_counts: dexCounts,
  },
  team_validation: teams, loaded_modules: loaded,
  rebuild: {scope: scopes, esbuild_version: esbuild.version, comparisons,
    mismatches: comparisons.filter(c => !c.equal),
    limitation: "Runtime JS/JSON comparison only; source maps are hashed separately. No server build is certified."},
  workload: "single-process scripted Showdown autoChoose; full snapshots; no model inference or training",
  state_bytes: stateBytes, microbenchmarks, games,
  aggregate: {elapsed_ms: gamesMs, completed_games: games.filter(g => g.ended).length,
    censored_games: games.filter(g => g.censored).length,
    boundaries: games.reduce((a,g) => a+g.boundaries,0),
    actor_decisions: games.reduce((a,g) => a+g.actor_decisions,0),
    completed_turns: games.reduce((a,g) => a+g.completed_turns,0)},
  strength: {status: "not_measured", reason: "Identical scripted autoChoose diagnostics are plumbing, not policy comparisons."},
};
process.stdout.write(JSON.stringify(result));
