"use strict";
// Trusted data export. Numeric IDs are stable in this pinned, hashed Dex;
// neither presence in the table nor successful validation means native support.
const fs = require("fs");
const {loadEngine, ReferenceBattle} = require("./selfplay_reference_env");
const Sim = loadEngine(process.argv[2]), input = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const dex = Sim.Dex.forFormat(input.format_id), norm = s => (s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
const sorted = xs => [...xs].sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
// Hidden Power's historical typed aliases share one effect ID. Export each
// canonical effect exactly once, using its canonical lookup rather than cache
// iteration order or an arbitrary typed alias.
const table = (kind, project) => sorted([...new Map(dex[kind].all().filter(x => x.exists)
  .map(x => [x.id, dex[kind].get(x.id)])).values()]).map((x, i) => ({numeric_id: i + 1, id: x.id, ...project(x)}));
const species = table("species", s => ({base_stats: s.baseStats, types: s.types,
  abilities: [...new Set(Object.values(s.abilities).map(norm))], weight_hg: Math.round(s.weightkg * 10),
  base_species: norm(s.baseSpecies), is_mega: !!s.isMega}));
const moves = table("moves", m => ({pp: m.pp, max_pp: m.noPPBoosts ? m.pp : (m.pp / 5 + 1) * 4,
  type: m.type, category: m.category, target: m.target, priority: m.priority,
  base_power: m.basePower, accuracy: m.accuracy, flags: m.flags}));
const items = table("items", i => ({mega_forms: typeof i.megaStone === "object" ?
  Object.fromEntries(Object.entries(i.megaStone).map(([s, f]) => [norm(s), norm(f)])) : {}}));
const abilities = table("abilities", () => ({}));
const natures = table("natures", n => ({plus: n.plus || null, minus: n.minus || null}));
// The conservative Dex also contains legacy placeholders such as Bird.
// Preserve their identity explicitly; this does not make their species legal.
const typeRows = dex.types.all().filter(t => t.exists).map(t => ({id: t.id, damage_taken: t.damageTaken, legacy_placeholder: false}));
for (const name of new Set(species.flatMap(s => s.types))) {
  const id = norm(name) || "typeless";
  if (!typeRows.some(t => t.id === id)) typeRows.push({id, damage_taken: null, legacy_placeholder: true});
}
const types = sorted(typeRows).map((t, i) => ({numeric_id: i + 1, ...t}));
for (const table of [species, moves, items, abilities, natures, types])
  if (new Set(table.map(row => row.id)).size !== table.length) throw Error("Duplicate canonical Dex identities");
const reference = [];
for (const row of input.teams) {
  const e = new ReferenceBattle(Sim, {format_id: input.format_id, teams: [row.runtime, row.runtime],
    seed: [1, 2, 3, 4], information_mode: "ots"});
  if (e.battle.ruleTable.has("levelclausemod") || e.battle.ruleTable.has("overflowstatmod"))
    throw Error("General roster ABI requires fixed-level Champions stat rules");
  reference.push({semantic_team_id: row.semantic_team_id, sets: e.rosters[0].map((r, i) => ({
    species: dex.species.get(r.set.species).id, stats: {hp: r.initial_hp, ...r.initial_stats},
    moves: r.initial_moves, source_move_order: row.runtime[i].moves,
    mega_form: norm(e.battle.actions.canMegaEvo(e.battle.sides[0].pokemon[i]) || "")
  })), preview_actor_views: e.views()});
}
fs.writeFileSync(process.argv[4], JSON.stringify({schema: "general-pinned-dex-v1", format_id: input.format_id,
  id_contract: "canonical-effect-id ascending, positive integers; zero denotes absent/unknown only; bound to engine hash",
  species, moves, items, abilities, natures, types, reference}, null, 2) + "\n");
