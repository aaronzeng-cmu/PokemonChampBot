#!/usr/bin/env node
"use strict";

// Local correctness oracle only. No server/client, network, or live imports.
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const {performance} = require("perf_hooks");
function canonical(x) {
  if (Array.isArray(x)) return x.map(canonical);
  if (x && typeof x === "object") return Object.fromEntries(Object.keys(x).sort().map(k => [k, canonical(x[k])]));
  return x;
}
const hash = x => crypto.createHash("sha256").update(JSON.stringify(canonical(x))).digest("hex");
const clone = x => JSON.parse(JSON.stringify(x));
const stats = ["hp", "atk", "def", "spa", "spd", "spe"];
const id = x => String(x || "").toLowerCase().replace(/[^a-z0-9]/g, "");

function explicitSpreads(text) {
  const problems = [];
  const blocks = text.trim().split(/\r?\n\s*\r?\n/);
  if (blocks.length !== 6) problems.push(`Expected six explicit set blocks, got ${blocks.length}`);
  for (const [i, block] of blocks.entries()) {
    problems.push(...explicitSetProblems(block, i));
  }
  return problems;
}

function explicitSetProblems(block, i) {
    const problems = [];
    const lines = block.split(/\r?\n/).map(s => s.trim());
    const ev = lines.filter(l => /^EVs:/i.test(l));
    if (ev.length !== 1) problems.push(`Set ${i}: explicit stat-point line required`);
    else {
      const seen = new Set();
      for (const token of ev[0].slice(4).trim().split("/")) {
        const match = token.trim().match(/^(\d+)\s+(HP|Atk|Def|SpA|SpD|Spe)$/i);
        if (!match || seen.has(id(match[2]))) problems.push(`Set ${i}: invalid/duplicate stat-point token ${token}`);
        if (match) seen.add(id(match[2]));
      }
    }
    if (lines.filter(l => /^[A-Za-z]+ Nature$/.test(l)).length !== 1) problems.push(`Set ${i}: explicit nature required`);
    return problems;
}

function semantic(set, dex) {
  return {species: dex.species.get(set.species).id, item: id(set.item), ability: id(set.ability),
    nature: id(set.nature), gender: set.gender || "", level: set.level,
    stat_system: "champions_points", points: {...set.evs}, ivs: {...set.ivs},
    moves: set.moves.map(id).sort(), tera_type: id(set.teraType)};
}
function core(s) { return {species: s.species, item: s.item, ability: s.ability, moves: s.moves}; }
function exportExplicit(sets, Sim) {
  return Sim.Teams.export(sets).trim().split(/\r?\n\s*\r?\n/).map(block =>
    /^EVs:/m.test(block) ? block : block.replace(/(^[^\n]+\n)/,"$1EVs: 0 HP\n")).join("\n\n")+"\n";
}
function sourceSpeciesEvidence(member, set, dex, normalizations, aliases = {}) {
  const label = member.species || member.name || member.slug;
  const declared = [...new Set(normalizations.filter(n => n.field === "species" && n.pokepaste_value === label).map(n => n.metavgc_value))];
  if (declared.length > 1) return null;
  // Archived records sometimes use a base slug for a regional form. Prefer the
  // complete public name and its explicitly recorded historical conversion.
  const resolved = declared[0] || aliases[label] || label;
  const source = dex.species.get(resolved);
  const target = dex.species.get(set.species);
  if (!source.exists || !target.exists) return null;
  const evidence = {source_label: label, resolved_species: source.id, target_species: target.id,
    conversion: declared.length ? "archived_species_normalization" : aliases[label] ? "explicit_project_alias" : "dex_identity"};
  if (source.id === target.id) return evidence;
  const item = dex.items.get(member.item || set.item);
  // Champions uses a base -> Mega map; conventional Showdown uses two strings.
  const transitions = typeof item.megaStone === "object" ? Object.entries(item.megaStone || {}) : [[item.megaEvolves, item.megaStone]];
  return source.isMega && transitions.some(([base, mega]) => id(base) === target.id && id(mega) === source.id)
    ? {...evidence, conversion: "engine_item_mega_transition", item: item.id} : null;
}
function tagsFor(sets) {
  const moves = new Set(sets.flatMap(s => s.moves));
  const abilities = new Set(sets.map(s => s.ability));
  const items = new Set(sets.map(s => s.item));
  const tags = [];
  const has = names => names.some(n => moves.has(n));
  if (has(["trickroom"])) tags.push("trick_room");
  if (has(["tailwind"])) tags.push("tailwind");
  if (has(["fakeout"])) tags.push("fake_out");
  if (has(["followme", "ragepowder"])) tags.push("redirection");
  if (has(["perishsong"])) tags.push("perish");
  if (has(["uturn", "voltswitch", "flipturn", "partingshot", "batonpass", "teleport"])) tags.push("pivot");
  if (has(["quiverdance", "nastyplot", "swordsdance", "calmmind", "bulkup", "dragondance"])) tags.push("setup");
  if (abilities.has("drought") || items.has("charizarditey") || has(["sunnyday"])) tags.push("sun");
  if (abilities.has("drizzle") || has(["raindance"])) tags.push("rain");
  if (abilities.has("snowwarning") || has(["snowscape"])) tags.push("snow");
  if (abilities.has("sandstream") || has(["sandstorm"])) tags.push("sand");
  if ([...abilities].some(a => ["grassy surge", "psychic surge", "electric surge", "misty surge"].map(id).includes(a))) tags.push("terrain");
  return tags.sort();
}

function validateCandidate(c, Sim, formatId) {
  const validator = new Sim.TeamValidator(formatId);
  const dex = Sim.Dex.forFormat(formatId);
  const problems = explicitSpreads(c.paste);
  if (c.stat_system !== "champions_points") problems.push("Conventional EVs require an explicit conversion arm; cannot reinterpret as Champions points");
  if (!c.original_paste) problems.push("Exact original public paste unavailable");
  const parsed = Sim.Teams.import(c.paste);
  if (!parsed || parsed.length !== 6) problems.push("Expected six parsed sets");
  if (problems.length) return {candidate_id: c.candidate_id, passed: false, problems};
  const before = clone(parsed);
  const engineProblems = validator.validateTeam(parsed) || [];
  if (engineProblems.length) return {candidate_id: c.candidate_id, passed: false, problems: engineProblems};
  for (let i = 0; i < 6; i++) {
    for (const field of ["evs", "nature", "moves", "item", "ability", "species"]) {
      if (JSON.stringify(canonical(before[i][field])) !== JSON.stringify(canonical(parsed[i][field]))) {
        problems.push(`Set ${i}: validator changed ${field}; explicit conversion required`);
      }
    }
    if (!dex.natures.get(parsed[i].nature).exists) problems.push(`Set ${i}: unknown nature`);
    if (stats.some(s => !Number.isInteger(parsed[i].evs[s]) || parsed[i].evs[s] < 0 || parsed[i].evs[s] > 32)) problems.push(`Set ${i}: invalid Champions point allocation`);
    if (Object.values(parsed[i].evs).reduce((a,b) => a+b,0) > validator.ruleTable.evLimit) problems.push(`Set ${i}: point budget exceeded`);
  }
  const originalSets = Sim.Teams.import(c.original_paste) || [];
  const rawBlocks = c.original_paste.trim().split(/\r?\n\s*\r?\n/);
  const normalizations = (c.provenance || []).flatMap(p => (p.source || {}).normalizations || []);
  const spreadProvenance = [], differences = [];
  for (let i = 0; i < 6; i++) {
    const set = parsed[i], raw = originalSets[i];
    const rawExplicit = rawBlocks[i] && !explicitSetProblems(rawBlocks[i], i).length;
    const rawIdentity = raw && sourceSpeciesEvidence(raw, set, dex, normalizations, c.source_identity_aliases);
    const equal = raw && rawExplicit && rawIdentity && hash(raw.evs) === hash(set.evs) && id(raw.nature) === id(set.nature);
    const secondary = (c.secondary_records || []).flatMap(r => (r || {}).pokemon || []).find(m =>
      m.evs && m.nature && sourceSpeciesEvidence(m, set, dex, normalizations, c.source_identity_aliases) && id(m.item) === id(set.item) && hash(m.evs) === hash(set.evs) && id(m.nature) === id(set.nature));
    let inferred = null;
    if (c.assumption_context) {
      const context=c.assumption_context, observed=context.observed_members[i];
      if (hash({species:dex.species.get(set.species).id,item:id(set.item),ability:id(set.ability),moves:set.moves.map(id).sort()}) !==
          hash({species:observed.species,item:observed.item,ability:observed.ability,moves:observed.moves})) {
        problems.push(`Set ${i}: observed composition changed in assumption arm`);
      } else {
        const {inferSpread}=require("./selfplay_spreads");
        inferred=inferSpread(observed,context.sets[i],context.donors,context.recipe,dex,validator.ruleTable.evLimit,context.team_trick_room);
        if (hash(inferred)!==hash(c.inferred_spreads[i]) || hash(inferred.points)!==hash(set.evs) || id(inferred.nature)!==id(set.nature)) {
          problems.push(`Set ${i}: deterministic spread assumption mismatch`); inferred=null;
        }
      }
    }
    const source = inferred?.status === "imputed" ? "project_spread_assumption" :
      equal ? (c.original_source_kind || "public_paste_retrieved_now") : secondary ? "archived_structured_source" :
      inferred?.status === "known" && ["public_paste","source_reported_unverified_aggregator"].includes(c.assumption_context.observed_members[i].point_source)
        ? c.assumption_context.observed_members[i].point_source === "public_paste" ? "public_source_normalized_fields" : "source_reported_unverified_aggregator" : null;
    if (!source) problems.push(`Set ${i}: normalized spread/nature has no exact source evidence`);
    spreadProvenance.push({slot: i, status: source === "project_spread_assumption" ? "imputed" : source ? "known" : "unknown", source,
      epistemic_limit: "Source-reported allocation; actual tournament spread and upstream imputation are not independently verified",
      stat_system: "champions_points", points: {...set.evs}, nature: set.nature,
      imputation: inferred?.imputation || null,
      observed_fields: c.assumption_context?.observed_members[i] || null,
      secondary_source_id: secondary ? (c.secondary_records || []).find(r => r && r.pokemon.includes(secondary)).id : null,
      source_identity: equal ? rawIdentity : secondary ? sourceSpeciesEvidence(secondary, set, dex, normalizations, c.source_identity_aliases) : null});
    if (raw) for (const field of ["species", "ability", "item", "level", "evs", "nature", "moves", "teraType"]) {
      if (hash(raw[field] === undefined ? null : raw[field]) !== hash(set[field] === undefined ? null : set[field])) {
        differences.push({slot: i, field, retrieved_original: raw[field] ?? null, normalized_input: set[field] ?? null});
      }
    }
  }
  if (problems.length) return {candidate_id: c.candidate_id, passed: false, problems};
  const battle = new Sim.Battle({formatid: formatId, seed: [1,2,3,4],
    p1: {name: "validation-p1", team: clone(parsed)}, p2: {name: "validation-p2", team: clone(parsed)}});
  const normalized = parsed.map((set, i) => {
    const pokemon = battle.sides[0].pokemon[i];
    const nature = dex.natures.get(set.nature);
    const base = pokemon.species.baseStats;
    const expected = {};
    for (const s of stats) {
      let n;
      if (battle.ruleTable.has("levelclausemod")) {
        n = Math.floor((2 * base[s] + 31 + Math.max(2 * set.evs[s] - 1, 0)) * pokemon.level / 100);
        n += s === "hp" ? pokemon.level + 10 : 5;
      } else n = base[s] + set.evs[s] + (s === "hp" ? 75 : 20);
      if (s === "hp" && base.hp === 1) n = 1;
      if (s !== "hp") n = Math.floor(n * (nature.plus === s ? 110 : nature.minus === s ? 90 : 100) / 100);
      expected[s] = n;
    }
    const actual = {hp: pokemon.maxhp, ...pokemon.baseStoredStats};
    if (hash(expected) !== hash(actual)) problems.push(`Set ${i}: independent stat formula disagrees with engine`);
    const s = semantic(set, dex);
    return {...s, semantic_set_id: hash(s), core_id: hash(core(s)), slot: i,
      move_order: set.moves.map(id), stats: actual, independently_calculated_stats: expected};
  });
  battle.destroy();
  return {candidate_id: c.candidate_id, passed: !problems.length, problems,
    semantic_team_id: hash(normalized.map(s => s.semantic_set_id).sort()), sets: normalized,
    normalized_paste: exportExplicit(parsed, Sim), packed_team: Sim.Teams.pack(parsed),
    spread_provenance: spreadProvenance, source_differences: differences, tags: tagsFor(normalized)};
}

function mechanicsInventory(results, Sim, formatId) {
  const dex = Sim.Dex.forFormat(formatId);
  const admitted = results.filter(r => r.passed);
  const sets = admitted.flatMap(r => r.sets);
  const categories = {species: new Set(sets.map(s => s.species)), moves: new Set(sets.flatMap(s => s.moves)),
    abilities: new Set(sets.map(s => s.ability)), items: new Set(sets.map(s => s.item).filter(Boolean)), conditions: new Set()};
  const queue = Object.entries(categories).flatMap(([kind, values]) => [...values].map(name => [kind, name]));
  const effects = [], unresolved = [], visited = new Set();
  const methodKinds = {setWeather:"conditions", setTerrain:"conditions", addPseudoWeather:"conditions",
    addVolatile:"conditions", removeVolatile:"conditions", addSideCondition:"conditions", addSlotCondition:"conditions",
    setStatus:"conditions", trySetStatus:"conditions", useMove:"moves", runMove:"moves", getMove:"moves",
    formeChange:"species", setSpecies:"species", setAbility:"abilities", setItem:"items"};
  function add(kind, name, from, via) {
    name = id(name); if (!name) return;
    categories[kind].add(name); queue.push([kind, name]); effects.push({from, to: `${kind}:${name}`, via});
  }
  function drainDependencies() { while (queue.length) {
    const [kind, name] = queue.shift(); const from = `${kind}:${name}`;
    if (visited.has(from)) continue; visited.add(from);
    const object = dex[kind].get(name);
    if (!object.exists) { unresolved.push({effect: from, reason: "unresolved literal/data reference"}); continue; }
    if (kind === "species") for (const a of Object.values(object.abilities || {})) add("abilities", a, from, "species.abilities");
    if (object.megaStone) {
      const forms=typeof object.megaStone==="object"?Object.values(object.megaStone):[object.megaStone];
      for (const form of forms) add("species",form,from,"megaStone");
    }
    function walk(value, key = "") {
      if (typeof value === "function") {
        const source = value.toString();
        for (const match of source.matchAll(/\b(setWeather|setTerrain|addPseudoWeather|addVolatile|removeVolatile|addSideCondition|addSlotCondition|setStatus|trySetStatus|useMove|runMove|getMove|formeChange|setSpecies|setAbility|setItem)\(\s*["']([^"']+)["']/g)) add(methodKinds[match[1]], match[2], from, `${key}.${match[1]}`);
        unresolved.push({effect: from, callback: key, reason: "Callback requires semantic review; literal dependency extraction is not a completeness proof", source_sha256: hash(source)});
      } else if (value && typeof value === "object") for (const [k,v] of Object.entries(value)) {
        if (["weather", "terrain", "pseudoWeather", "status", "volatileStatus", "sideCondition", "slotCondition"].includes(k) && typeof v === "string") add("conditions", v, from, k);
        if (k === "condition") add("conditions", name, from, "embedded condition");
        walk(v, `${key}.${k}`);
      }
    }
    // Only mechanic data/callbacks, avoiding cached parent-Dex graphs.
    for (const [key, value] of Object.entries(object)) if (!key.startsWith("_")) walk(value, key);
  } }
  drainDependencies();
  const corpusTransitive = Object.fromEntries(Object.entries(categories).map(([k,v]) => [k, [...v].sort()]));
  // Explicit off-corpus legal witnesses: mutate one move then validate the entire team.
  const adversarialMoves = ["perishsong", "encore", "disable", "imprison", "trickroom", "wideguard", "ragepowder", "followme", "uturn", "batonpass", "skillswap", "transform", "metronome", "sleeptalk", "roar", "infestation"];
  const witnesses = [], allCorpusMoves = new Set(sets.flatMap(s => s.moves));
  for (const move of adversarialMoves) {
    let found = null;
    for (const row of admitted) {
      const baseTeam = Sim.Teams.unpack(row.packed_team);
      for (let slot = 0; slot < 6 && !found; slot++) {
        if (baseTeam[slot].moves.map(id).includes(move)) continue;
        const team = clone(baseTeam); team[slot].moves[0] = dex.moves.get(move).name;
        if (!(new Sim.TeamValidator(formatId).validateTeam(team) || []).length) found = {move, source_team_id: row.semantic_team_id,
          slot, species: row.sets[slot].species, packed_team: Sim.Teams.pack(team), semantic_team_sha256: hash(team),
          move_absent_from_corpus: !allCorpusMoves.has(move)};
      }
      if (found) break;
    }
    if (!found && admitted.length) {
      // Off-corpus species are real opponents too. Certify concrete complete-team witnesses.
      const special = {followme: [["Indeedee-F", "Psychic Surge"], ["Clefable", "Magic Guard"]],
        transform: [["Ditto", "Imposter"]], metronome: [["Clefable", "Magic Guard"], ["Sableye", "Prankster"]]};
      for (const [species, ability] of special[move] || []) {
        const team = Sim.Teams.unpack(admitted[0].packed_team);
        team[0] = {name: species, species, ability, item: "", nature: "Bold", level: 50,
          evs: {hp:32,atk:0,def:32,spa:0,spd:2,spe:0}, ivs: {hp:31,atk:31,def:31,spa:31,spd:31,spe:31}, moves: [dex.moves.get(move).name]};
        if (!(new Sim.TeamValidator(formatId).validateTeam(team) || []).length) {
          found = {move, source_team_id: admitted[0].semantic_team_id, slot:0,
            species:dex.species.get(species).id, packed_team:Sim.Teams.pack(team), semantic_team_sha256:hash(team),
            move_absent_from_corpus:!allCorpusMoves.has(move), species_absent_from_corpus:!sets.some(s => s.species === dex.species.get(species).id)};
          break;
        }
      }
    }
    witnesses.push(found || {move, status: "no_legal_witness_found_in_source_rosters_or_explicit_candidates"});
  }
  for (const witness of witnesses.filter(w => w.packed_team)) {
    for (const set of Sim.Teams.unpack(witness.packed_team)) {
      add("species", set.species, `witness:${witness.move}`, "validated off-corpus opponent");
      add("abilities", set.ability, `witness:${witness.move}`, "validated off-corpus opponent");
      add("items", set.item, `witness:${witness.move}`, "validated off-corpus opponent");
      for (const move of set.moves) add("moves", move, `witness:${witness.move}`, "validated off-corpus opponent");
    }
  }
  drainDependencies();
  const upperBound = Object.fromEntries(["species", "moves", "abilities", "items"].map(k => [k,
    dex[k].all().filter(o => o.exists).map(o => ({id: o.id, is_nonstandard: o.isNonstandard || null})).sort((a,b) => a.id.localeCompare(b.id))]));
  upperBound.conditions = [...new Set([...Object.keys(dex.data.Conditions),
    ...["moves", "abilities", "items"].flatMap(k => dex[k].all().filter(o => o.condition).map(o => o.id))])].sort();
  return {schema_version: 1, format_id: formatId,
    corpus_mega_items: [...categories.items].filter(name=>dex.items.get(name).megaStone).sort(),
    corpus_transitive: corpusTransitive,
    corpus_and_witness_transitive: Object.fromEntries(Object.entries(categories).map(([k,v]) => [k, [...v].sort()])),
    dependency_edges: effects, unresolved_callbacks_and_references: unresolved,
    off_corpus: {legal_validated_witnesses: witnesses, conservative_dex_envelope: upperBound,
      limitation: "Envelope deliberately includes illegal/nonstandard entries; only full-team validator witnesses are certified legal. Dynamic/copy/random effects require this broad bound and manual closure review."},
    supported_domain: {reference: "Pinned Showdown current-format validator and simulator; P2 information/decision contract pending",
      fast_backend: "none implemented; no mechanics are certified for a fast backend"},
    required_interactions: ["spread damage + targeting + redirection", "Protect chains + priority + Fake Out", "speed ties + Trick Room + Tailwind",
      "weather/terrain + damage + entry/end-turn abilities", "Mega forms + typing/stats/abilities + move order", "switching + trapping + hazards",
      "pivots before queued moves + one-sided waits", "simultaneous faints + single/double forced replacement + empty bench",
      "Perish counters + trapping + residual terminal outcomes", "status/sleep/confusion + volatile counters", "PP/Struggle + choice locks + recharge",
      "items/berries + Knock Off/Trick + consumption", "multi-hit + spread + secondary effects", "Transform/Skill Swap/copied/random moves + off-corpus closure"],
    coverage_status: "P1 inventory and conservative requirements only; no fast-engine or P2 correctness coverage claimed"};
}

function main() {
  const root = path.resolve(process.argv[2]);
  const input = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
  const Sim = require(path.join(root, "dist/sim"));
  const format = Sim.Dex.formats.get(input.format_id);
  if (!format.exists || format.gameType !== "doubles" || Sim.Dex.forFormat(input.format_id).currentMod !== "champions") throw Error("Expected selected Champions doubles format");
  const start = performance.now();
  const results = input.candidates.map(c => validateCandidate(c, Sim, input.format_id));
  const validationMs = performance.now() - start;
  const baselineResults = (input.baseline_teams || []).map(c => validateCandidate(c, Sim, input.format_id));
  const inventory = mechanicsInventory(results, Sim, input.format_id);
  const rules = [...Sim.Dex.formats.getRuleTable(format).entries()];
  process.stdout.write(JSON.stringify({schema_version:1, format_id: input.format_id,
    rule_table_sha256: hash(rules), rule_table: rules, results, baseline_results: baselineResults, mechanics: inventory,
    timing: {validation_ms: validationMs, candidates: results.length, admitted_candidates: results.filter(r => r.passed).length,
      note: "Includes parsing, strict preflight, current-format validation, independent stat checks and six-member Battle creation; excludes source retrieval and mechanics inventory."}}));
}
if (require.main === module) main();
module.exports = {explicitSpreads, exportExplicit, sourceSpeciesEvidence, validateCandidate, mechanicsInventory, hash};
