#!/usr/bin/env node
"use strict";
// Pikapro -> P3BS actor views. Builds each player's observation and decision request
// with the project's own knowledge journal and request codec from Pikapro's raw
// protocol log, Showdown request JSON, open team sheets and live own-side state.
// The pinned engine is used only for the Dex, team unpacking and request geometry.
const readline = require("readline");
const K = require("./selfplay_knowledge");
const A = require("./selfplay_actions");
const {loadEngine} = require("./selfplay_reference_env");
const {copy} = A;
const Sim = loadEngine(process.argv[2]), games = new Map();

function sheet(line, genders) {
  // Mirrors the reference publishedSheets whitelist and ordering for one |showteam| line.
  // Pikapro 0.2.0 prints a different gender on the sheet than its battle assigns for
  // unfixed-gender sets. Gender is public at preview, so take it from the |poke| lines.
  const prefix = line.slice(0, line.indexOf("|", "|showteam|".length) + 1);
  return Sim.Teams.unpack(line.slice(prefix.length)).map(s => {
    const row = {species: s.species, item: s.item, ability: s.ability, moves: [...s.moves].sort(),
      nature: s.nature, gender: genders.has(s.species) ? genders.get(s.species) : (s.gender || ""), level: s.level};
    for (const key of ["gigantamax", "teraType", "hpType"]) if (s[key]) row[key] = s[key];
    return row;
  }).sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));
}

function open(op) {
  const helper = new Sim.Battle({formatid: op.format_id, seed: [1, 2, 3, 4],
    p1: {name: "p1", team: op.packed[0]}, p2: {name: "p2", team: op.packed[1]}});
  const rosters = helper.sides.map(side => side.pokemon.map((p, i) => ({id: `r${i}`, set: copy(p.set),
    initial_hp: p.maxhp, initial_stats: copy(p.baseStoredStats),
    initial_moves: p.moveSlots.map(m => ({id: m.id, pp: m.pp, max_pp: m.maxpp}))})));
  if (op.mode === "ots" && (!Array.isArray(op.sheet_lines) || op.sheet_lines.length !== 2)) throw Error("Open sheets need both lines");
  const genders = [1, 2].map(n => new Map((op.preview_log || []).filter(l => l.startsWith(`|poke|p${n}|`)).map(l => {
    const [species, , gender] = l.split("|")[3].split(", ");
    return [species, gender && gender.length === 1 ? gender : ""];
  })));
  const env = {helper, rosters, mode: op.mode, format: op.format_id, log: [], sheetsInserted: op.mode !== "ots",
    sheets: op.mode === "ots" ? op.sheet_lines.map((line, i) => sheet(line, genders[i])) : [null, null],
    sheetLines: op.mode === "ots" ? op.sheet_lines : [], knowledge: [K.initial(), K.initial()], cursor: 0,
    revisions: [0, 0], previewDone: false, idFor: (side, p) => p?.set.name, battle: null};
  games.set(op.id, env);
  return {rosters};
}

function shimPokemon(record, entry, side, position) {
  // record: Pikapro live own-side state; entry: the request's switch data for the same member.
  return {set: {name: record.id}, hp: record.hp, maxhp: record.maxhp, status: record.status, item: record.item,
    ability: record.ability, fainted: record.hp === 0, isActive: record.active_slot !== null, position,
    switchFlag: !!record.switch_flag, moveSlots: record.moves.map(m => ({id: m.id, pp: m.pp, maxpp: m.max_pp})),
    getSwitchRequestData: () => ({stats: record.stats}), side,
    getLocOf: () => -(position + 1)};
}

function update(op) {
  const env = games.get(op.id); if (!env) throw Error("Unknown Pikapro game");
  // Reference order: header and preview lines, the published sheets, then the battle. Lines arrive
  // incrementally (``raw_tail``) or as the whole log (``raw_log``, parity harness).
  const tail = op.raw_tail !== undefined ? op.raw_tail : op.raw_log.slice(env.received || 0);
  env.received = (env.received || 0) + tail.length;
  for (const line of tail) {
    env.log.push(line);
    if (!env.sheetsInserted && (line === "|teampreview" || line.startsWith("|teampreview|"))) {
      env.log.push(...env.sheetLines); env.sheetsInserted = true;
    }
  }
  const log = env.log;
  const sides = [0, 1].map(i => {
    const records = op.live[i], request = op.requests[i];
    const side = {n: i, activeRequest: request, pokemon: [], active: []};
    const order = request?.side?.pokemon ? request.side.pokemon.map(p => p.ident.split(": ")[1]) : records.map(r => r.id);
    side.pokemon = order.map((id, k) => shimPokemon(records.find(r => r.id === id), null, side, k));
    side.active = [0, 1].map(slot => side.pokemon.find(p => records.find(r => r.id === p.set.name).active_slot === slot) || null);
    side.pokemon.forEach(p => { if (p.isActive) p.position = side.active.indexOf(p); });
    return side;
  });
  env.battle = {log, sides, ended: op.ended, winner: op.winner, dex: env.helper.dex, actions: env.helper.actions,
    activePerHalf: env.helper.activePerHalf, gameType: env.helper.gameType,
    validTargetLoc: (t, source, type) => env.helper.validTargetLoc(t, source, type)};
  env.revisions = op.revisions; env.previewDone = op.preview_done;
  K.update(env);
  return {views: [0, 1].map(s => ({observation: K.observation(env, s), request: A.request(env, s)}))};
}

function command(op) {
  const env = games.get(op.id); if (!env) throw Error("Unknown Pikapro game");
  const view = A.request(env, op.side);
  return {command: A.command(env, op.side, view, op.choice)};
}

function menu(op) {
  // Every legal joint choice in the project's request contract, as Showdown choice strings.
  const env = games.get(op.id); if (!env) throw Error("Unknown Pikapro game");
  const view = A.request(env, op.side);
  if (view.phase === "preview") return {phase: view.phase, choices: view.preview_orders.map(order =>
    A.command(env, op.side, view, {decision_id: view.decision_id, order}))};
  if (!view.requires_action) return {phase: view.phase, choices: []};
  return {phase: view.phase, choices: view.legal_pairs.map(codes => A.command(env, op.side, view, {decision_id: view.decision_id, codes}))};
}

function pack(op) {
  const teams = op.teams.map(team => {
    const sets = copy(team).map(s => ({name: s.name, species: s.species, item: s.item, ability: s.ability, nature: s.nature,
      gender: s.gender, level: s.level, evs: s.points || s.evs, ivs: s.ivs, moves: s.moves, teraType: s.tera_type || s.teraType}));
    if (sets.length !== 6) throw Error("Six-member team required");
    sets.forEach((s, i) => { s.name = `r${i}`; });
    const errors = new Sim.TeamValidator(op.format_id).validateTeam(sets) || [];
    if (errors.length) throw Error(`Illegal reference team: ${errors.join("; ")}`);
    return Sim.Teams.pack(sets);
  });
  return {packed: teams};
}

function clone(op) {
  // An independent journal for a forked battle. The helper, rosters and sheets are read-only.
  const env = games.get(op.id); if (!env) throw Error("Unknown Pikapro game");
  if (games.has(op.to)) throw Error("Game id already exists");
  games.set(op.to, {...env, log: [...env.log], knowledge: structuredClone(env.knowledge), revisions: [...env.revisions]});
  return {cloned: true};
}

function run(op) {
  if (op.op === "open") { if (games.has(op.id)) throw Error("Game id already exists"); return open(op); }
  if (op.op === "clone") return clone(op);
  if (op.op === "update") return update(op);
  if (op.op === "command") return command(op);
  if (op.op === "menu") return menu(op);
  if (op.op === "pack") return pack(op);
  if (op.op === "close") { games.delete(op.id); return {closed: true}; }
  throw Error("Unsupported Pikapro view operation");
}

readline.createInterface({input: process.stdin}).on("line", line => {
  try {
    const message = JSON.parse(line);
    const results = message.operations.map(op => {
      try { return {ok: true, result: run(op)}; }
      catch (error) { return {ok: false, error: String(error.stack || error.message)}; }
    });
    process.stdout.write(JSON.stringify({results}) + "\n");
  } catch (error) { process.stdout.write(JSON.stringify({error: String(error.message)}) + "\n"); }
});
