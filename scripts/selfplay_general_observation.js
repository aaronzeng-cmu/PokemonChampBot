"use strict";
// Independent P2-to-general-doubles-v2 actor adapter; never reads battle truth.
const norm = s => (s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
const canonical = x => Array.isArray(x) ? x.map(canonical) : x && typeof x === "object" ?
  Object.fromEntries(Object.keys(x).sort().map(k => [k, canonical(x[k])])) : x;
function project(view, dex) {
  const o = view.observation, r = view.request, ids = {};
  if (o.schema !== "observation-v1" || r.schema !== "decision-request-v2" || "diagnostic_truth" in o || !["cts", "ots"].includes(o.information_mode))
    throw Error("Expected a detached CTS/OTS P2 actor view");
  for (const kind of ["species", "moves", "items", "abilities", "natures"]) ids[kind] = new Map(dex[kind].map(x => [x.id, x.numeric_id]));
  const code = (kind, value) => {if (!value) return 0; const v = ids[kind].get(norm(value)); if (!v) throw Error(`Unknown ${kind} ${value}`); return v;};
  const stats = ["hp", "atk", "def", "spa", "spd", "spe"], gender = {"": 0, M: 1, F: 2, N: 3}, status = {"": 0, brn: 1, par: 2, psn: 3, tox: 4, slp: 5, frz: 6, fnt: 7};
  const own = [], calculated = [], allocations = [], own_moves = [];
  for (const p of o.own) {
    const s = p.set;
    own.push([code("species", s.species), code("items", p.item), code("abilities", p.ability), code("natures", s.nature),
      gender[s.gender], s.level, p.hp.hp, p.hp.max_hp, p.brought === null ? -1 : Number(p.brought), p.active_slot === null ? -1 : p.active_slot, status[p.status]]);
    calculated.push(stats.map(k => k === "hp" ? p.hp.max_hp : p.stats[k]));
    allocations.push([...stats.map(k => s.points[k]), ...stats.map(k => s.ivs[k])]);
    if (p.moves.length > 4) throw Error("Four current slots required");
    own_moves.push([...p.moves.map(m => [code("moves", m.id), m.pp, m.max_pp]), ...Array.from({length: 4 - p.moves.length}, () => [0, 0, 0])]);
  }
  const k = o.public, foe = [], foe_moves = [];
  for (const [key, p] of Object.entries(k.creatures).filter(([_, p]) => p.side === "foe").sort((a, b) => Number(a[1].id.slice(4)) - Number(b[1].id.slice(4)))) {
    const seen = Number(p.id.slice(4)), hp = p.hp, interval = hp?.fraction_interval;
    foe.push([seen, p.species ? code("species", p.species) : -1, hp?.fraction === null || !hp ? -1 : Math.round(hp.fraction * 100),
      ...(interval ? interval.map(v => Math.round(v * 100)) : [-1, -1]), hp ? Number(hp.fainted) : -1, k.active.foe.indexOf(key),
      p.item.known ? code("items", p.item.value) : -1, p.ability.known ? code("abilities", p.ability.value) : -1]);
    foe_moves.push(...p.moves.map(m => [seen, code("moves", m)]));
  }
  const preview = k.preview.foe.map(p => {const tokens = p.details.split(", "), level = tokens.slice(1).find(t => /^L\d+$/.test(t)), g = tokens.slice(1).find(t => ["M", "F", "N"].includes(t));
    return [code("species", p.species), level ? Number(level.slice(1)) : -1, gender[g || ""]];});
  const sheets = o.open_team_sheet || [], context = {public: k, own_menu: o.own_menu, terminal: o.terminal, own_status_ranges: o.own.map(p => p.status_remaining_range)};
  return {schema: "general-doubles-v2", phase: r.phase, revision: Number(r.decision_id), pairs: r.legal_pairs || [],
    preview_orders: (r.preview_orders || []).map(row => row.map(v => Number(v.slice(1)))), observation: {
      own, stats: calculated, allocations, own_moves, foe, foe_moves, preview,
      sheet: sheets.map(s => [code("species", s.species), code("items", s.item), code("abilities", s.ability), code("natures", s.nature), gender[s.gender], s.level]),
      sheet_moves: sheets.map(s => [...s.moves.map(m => code("moves", m)), ...Array(4 - s.moves.length).fill(0)]),
      field: [o.turn, Number(o.information_mode === "ots"), o.terminal ? {win: 1, loss: -1, tie: 0}[o.terminal.outcome] : 0],
      context: [...Buffer.from(JSON.stringify(canonical(context)), "utf8")]}};
}
module.exports = {project};
if (require.main === module) {
  const fs = require("fs"), dex = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const views = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
  fs.writeFileSync(process.argv[4], JSON.stringify(views.map(v => project(v, dex))) + "\n");
}
