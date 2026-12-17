"use strict";
const {copy} = require("./selfplay_actions");
const id = s => (s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
const EVENTS = new Set(["poke", "switch", "drag", "replace", "swap", "move", "cant", "faint", "turn", "upkeep", "win", "tie",
  "-damage", "-heal", "-sethp", "-status", "-curestatus", "-cureteam", "-boost", "-unboost", "-setboost", "-clearboost", "-clearallboost",
  "-clearpositiveboost", "-clearnegativeboost", "-copyboost", "-swapboost", "-invertboost", "-start", "-end", "-singleturn", "-singlemove",
  "-sidestart", "-sideend", "-swapsideconditions", "-fieldstart", "-fieldend", "-weather", "-fieldactivate", "-activate",
  "-item", "-enditem", "-ability", "-endability", "-formechange", "detailschange", "-mega", "-terastallize", "-transform",
  "-fail", "-miss", "-immune", "-crit", "-supereffective", "-resisted", "-notarget", "-prepare", "-mustrecharge", "-hitcount", "-zpower", "-anim", "-block"]);
function hp(token, quantized = true) {
  if (!token) return null;
  if (/fnt/.test(token)) return {fainted: true, fraction: 0, fraction_interval: [0, 0], exact: null, status: null};
  const [health, status] = token.split(" "), [n, d] = health.split("/").map(v => parseInt(v, 10));
  // Champions floors percentages (living HP is at least 1%), unlike ordinary
  // Showdown's ceiling. Color suffixes disambiguate exactly 20%/50%.
  let interval = quantized && d === 100 ? (n === 100 ? [1, 1] : [n === 1 ? 0 : n / 100, (n + 1) / 100]) : null;
  if (interval && ((n === 20 && health.endsWith("r")) || (n === 50 && health.endsWith("y")))) interval = [n / 100, n / 100];
  return {fainted: false, fraction: Number.isFinite(n / d) ? n / d : null,
    fraction_interval: interval, exact: !quantized && Number.isFinite(d) ? {hp: n, max_hp: d} : null, status: status || ""};
}
function initial() { return {schema: "player-knowledge-v2", turn: 0, events: [], aliases: {}, creatures: {}, next_appearance: 0,
  preview: {ally: [], foe: []}, active: {ally: [null, null], foe: [null, null]},
  field: {weather: null, terrain: null, conditions: {}}, side_conditions: {ally: {}, foe: {}}}; }
// Side identities and bench Pokemon share the slotless protocol spelling.
// Only explicitly Pokemon-valued arguments may create a bench appearance.
const SIDE_FIRST = new Set(["poke", "-sidestart", "-sideend", "-cureteam"]);
const NON_POKEMON_FIRST = new Set([...SIDE_FIRST, "turn", "upkeep", "win", "tie", "-clearallboost",
  "-swapsideconditions", "-fieldstart", "-fieldend", "-weather", "-fieldactivate"]);
const OTHER_POKEMON = {move: [2], "-anim": [2], "-sethp": [2], "-copyboost": [1], "-swapboost": [1], "-transform": [1]};
function entity(k, ident, owner, create = true) {
  const match = /^(p[12])([ab])?: (.*)$/.exec(ident || "");
  if (!match) return null;
  const relative = match[1] === owner ? "ally" : "foe", alias = `${relative}:${match[3]}`;
  if (!create && !k.aliases[alias]) return null;
  if (!k.aliases[alias]) k.aliases[alias] = relative === "ally" ? match[3] : `seen${Object.values(k.creatures).filter(p => p.side === "foe").length}`;
  const key = `${relative}:${k.aliases[alias]}`;
  k.creatures[key] ||= {id: k.aliases[alias], side: relative, details: null, species: null, types: null,
    hp: null, status: null, status_remaining_range: [null, null], item: {known: false, value: null}, ability: {known: false, value: null},
    moves: [], move_history: [], boosts: {}, volatiles: {}, brought_evidence: "public-appearance", identity_uncertain: true};
  return {key, mon: k.creatures[key], relative, slot: match[2] ? match[2].charCodeAt(0) - 97 : null, alias};
}
function eventFields(k, args, type, owner) {
  return args.map((value, i) => {
    const pokemonArgument = (i === 0 && !NON_POKEMON_FIRST.has(type)) || OTHER_POKEMON[type]?.includes(i);
    if (i === 0 && SIDE_FIRST.has(type)) return value.slice(0, 2) === owner ? "ally" : "foe";
    return value.replace(/p[12][ab]?: [^|\[\]]+/g, found => {
      const ident = found.trimEnd();
      // Players are named p1/p2 by this wrapper. [of] can name a side or a
      // Pokemon, including a bench member; a side never consults aliases.
      const sideIdent = /^(p[12]): \1$/.test(ident);
      const x = sideIdent ? null : entity(k, ident, owner, !!pokemonArgument || value.startsWith("[of] ") || /^p[12][ab]: /.test(ident));
      return (x ? `${x.relative}${x.slot === null ? "" : x.slot}:${x.mon.id}` : ident.slice(0, 2) === owner ? "ally" : "foe") + found.slice(ident.length);
    }).replace(/\bp([12])(?=:|$)/g, side => side === owner ? "ally" : "foe");
  });
}
function details(mon, value, dex) {
  mon.details = value; mon.species = value.split(",")[0];
  for (const token of value.split(", ").slice(1)) {
    if (/^L\d+$/.test(token)) mon.level = Number(token.slice(1));
    if (["M", "F", "N"].includes(token)) mon.gender = token;
  }
  const species = dex.species.get(mon.species);
  mon.types = species.exists ? [...species.types] : null;
  mon.type_evidence = "public-appearance"; // Illusion/Transform can differ from true identity.
}
function duration(name, turn, kind) {
  const n = id(name.replace(/^(move|ability): /, ""));
  let range = [null, null];
  if (["trickroom", "wonderroom", "magicroom", "gravity"].includes(n)) range = [5, 5];
  if (n === "tailwind") range = [4, 4];
  if (["reflect", "lightscreen", "auroraveil", "safeguard", "mist"].includes(n)) range = [5, ["reflect", "lightscreen", "auroraveil"].includes(n) ? 8 : 5];
  if (kind === "terrain" || (kind === "weather" && ["raindance", "sunnyday", "sandstorm", "snow", "hail"].includes(n))) range = [5, 8];
  return {id: n, started_turn: turn, elapsed_upkeeps: 0, remaining_range: range, source: "public-events"};
}
// Identity-specific knowledge is an attributed public evidence journal. A
// nickname can denote an Illusion appearance and its genuine teammate at
// different times. Rebuilding from the journal preserves older genuine
// observations while moving only the corrected entry's evidence.
function rebuildIdentity(mon) {
  mon.moves = []; mon.move_history = [];
  mon.item = {known: false, value: null}; mon.ability = {known: false, value: null};
  for (const row of (mon.identity_evidence || []).sort((a, b) => a.event_index - b.event_index)) {
    if (row.kind === "move") {
      if (!mon.moves.includes(row.move)) mon.moves.push(row.move);
      mon.move_history.push({move: row.move, turn: row.turn, evidence: copy(row.evidence),
        event_index: row.event_index, appearance: row.appearance});
    } else mon[row.kind] = copy(row.value);
  }
}
function reveal(k, mon, kind, value, fields) {
  (mon.identity_evidence ||= []).push({kind, ...(kind === "move" ? {move: value} : {value: copy(value)}),
    appearance: mon.appearance ?? null, event_index: k.events.length - 1, turn: k.turn, evidence: copy(fields)});
  rebuildIdentity(mon);
}
const BATTLE_KNOWLEDGE = ["hp", "status", "status_elapsed_upkeeps", "status_remaining_range", "boosts", "volatiles"];
function ingest(k, line, owner, dex) {
  const p = line.split("|"), type = p[1];
  if (!EVENTS.has(type)) return;
  const e = NON_POKEMON_FIRST.has(type) ? null : entity(k, p[2], owner), mon = e?.mon;
  // Every retained event is perspective-relative. Nicknames and original team
  // indices never become opposing roster IDs; all public annotations remain.
  const fields = eventFields(k, p.slice(2), type, owner);
  k.events.push({type, fields, turn: type === "turn" ? Number(p[2]) : k.turn});
  if (type === "turn") {
    k.turn = Number(p[2]);
    for (const m of Object.values(k.creatures)) for (const [name, v] of Object.entries(m.volatiles)) {
      if (v.lifetime === "singleturn" && v.started_turn < k.turn) delete m.volatiles[name];
    }
    return;
  }
  if (type === "poke") {
    k.preview[p[2] === owner ? "ally" : "foe"].push({details: p[3], species: p[3].split(",")[0]}); return;
  }
  if (["switch", "drag", "replace"].includes(type) && mon) {
    const previousKey = k.active[e.relative][e.slot], previous = k.creatures[previousKey];
    if (type === "replace") {
      // Identity correction has no HP payload and is not a switch. Carry only
      // the active appearance's public battle state, never simulator truth.
      if (previous) {
        const history = {from: previousKey, details: previous.details, turn: k.turn, evidence: fields};
        const types = previous.volatiles.typechange || previous.volatiles.typeadd ? copy(previous.types) : null;
        for (const key of BATTLE_KNOWLEDGE)
          if (previous[key] !== undefined) mon[key] = copy(previous[key]);
        history.appearance = previous.appearance;
        mon.appearance_history = [...copy(mon.appearance_history || []), history];
        if (previous !== mon) {
          previous.identity_uncertain = true; previous.reconciled_to = e.key;
          previous.brought_evidence = previous.prior_appearance?.brought_evidence || "reconciled-appearance";
          const evidence = previous.identity_evidence || [];
          const transferred = evidence.filter(row => row.appearance === previous.appearance);
          previous.identity_evidence = evidence.filter(row => row.appearance !== previous.appearance);
          (mon.identity_evidence ||= []).push(...copy(transferred));
          mon.appearance = previous.appearance;
          rebuildIdentity(previous); rebuildIdentity(mon);
          // Raw protocol events are immutable. This link documents corrected
          // ownership without rewriting their historical appearance spelling.
          (previous.identity_corrections ||= []).push({...copy(history), to: e.key,
            event_indices: transferred.map(row => row.event_index)});
          if (previous.prior_appearance) for (const key of BATTLE_KNOWLEDGE)
            previous[key] = copy(previous.prior_appearance[key]);
          delete previous.appearance; delete previous.prior_appearance;
        }
        details(mon, p[3], dex);
        if (types) mon.types = types;
      }
      else details(mon, p[3], dex);
      mon.brought_evidence = "public-appearance"; delete mon.reconciled_to;
      mon.identity_uncertain = false;
    } else {
      const priorPublicEvidence = mon.appearance !== undefined || mon.identity_evidence?.length || mon.hp !== null || mon.status !== null;
      mon.prior_appearance = !priorPublicEvidence ? null :
        Object.fromEntries([...BATTLE_KNOWLEDGE, "brought_evidence"].map(key => [key, copy(mon[key] ?? null)]));
      mon.appearance = k.next_appearance++;
      const cause = id((p.find(v => v.startsWith("[from] ")) || "").slice(7));
      const pass = cause === "batonpass", shed = cause === "shedtail";
      const boosts = pass && previous ? copy(previous.boosts) : {};
      const volatiles = {};
      if ((pass || shed) && previous) for (const [name, value] of Object.entries(previous.volatiles)) {
        // Static pinned Dex mechanics, not the opponent's volatile truth.
        const condition = dex.conditions.getByID(name);
        // Presentation markers such as typechange are not engine volatiles.
        if ((!shed || name === "substitute") && condition.exists && !condition.noCopy) volatiles[name] = copy(value);
      }
      if (previous && previous !== mon) { previous.boosts = {}; previous.volatiles = {}; }
      details(mon, p[3], dex); mon.hp = hp(p[4], e.relative === "foe"); mon.status = mon.hp?.status ?? null;
      mon.boosts = boosts; mon.volatiles = volatiles;
      mon.brought_evidence = "public-appearance"; delete mon.reconciled_to;
    }
    k.active[e.relative][e.slot] = e.key;
    mon.status_elapsed_upkeeps ??= 0;
  } else if (type === "swap" && mon) {
    const slot = Number(p[3]);
    [k.active[e.relative][e.slot], k.active[e.relative][slot]] = [k.active[e.relative][slot], k.active[e.relative][e.slot]];
  } else if (["-damage", "-heal", "-sethp"].includes(type) && mon) {
    mon.hp = hp(p[3], e.relative === "foe"); mon.status = mon.hp?.status ?? null;
    if (type === "-sethp" && p[4]) { const other = entity(k, p[4], owner); if (other) other.mon.hp = hp(p[5], other.relative === "foe"); }
  } else if (type === "faint" && mon) { mon.hp = hp("0 fnt"); mon.volatiles = {}; }
  else if (type === "move" && mon) {
    reveal(k, mon, "move", id(p[3]), fields);
  } else if (type === "-status" && mon) { mon.status = p[3]; mon.status_elapsed_upkeeps = 0; }
  else if (type === "-curestatus" && mon) { mon.status = ""; mon.status_elapsed_upkeeps = 0; }
  else if (["-item", "-enditem", "-ability", "-endability"].includes(type) && mon) {
    const key = type.includes("item") ? "item" : "ability";
    reveal(k, mon, key, {known: true, value: type.startsWith("-end") ? "" : id(p[3]), revealed: id(p[3])}, fields);
  } else if (["-formechange", "detailschange"].includes(type) && mon) { details(mon, p[3], dex); }
  else if (type === "-terastallize" && mon) { mon.types = [p[3]]; mon.tera_type = p[3]; }
  else if (["-boost", "-unboost", "-setboost"].includes(type) && mon) {
    mon.boosts[p[3]] = type === "-setboost" ? Number(p[4]) : (mon.boosts[p[3]] || 0) + Number(p[4]) * (type === "-unboost" ? -1 : 1);
  } else if (type === "-clearboost" && mon) { mon.boosts = {}; }
  else if (type === "-clearallboost") { for (const key of [...k.active.ally, ...k.active.foe].filter(Boolean)) k.creatures[key].boosts = {}; }
  else if (["-clearpositiveboost", "-clearnegativeboost", "-invertboost"].includes(type) && mon) {
    for (const [stat, value] of Object.entries(mon.boosts)) {
      if (type === "-invertboost") mon.boosts[stat] = -value;
      else if ((value > 0 && type === "-clearpositiveboost") || (value < 0 && type === "-clearnegativeboost")) mon.boosts[stat] = 0;
    }
  } else if (["-copyboost", "-swapboost"].includes(type) && mon) {
    const other = entity(k, p[3], owner)?.mon;
    if (other) {
      const stats = p[4] && !p[4].startsWith("[") ? p[4].split(", ") : ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
      for (const stat of stats) {
        const old = mon.boosts[stat] || 0; mon.boosts[stat] = other.boosts[stat] || 0;
        if (type === "-swapboost") other.boosts[stat] = old;
      }
    }
  } else if (type === "-transform" && mon) {
    const other = entity(k, p[3], owner)?.mon;
    if (other) { mon.types = copy(other.types); mon.boosts = copy(other.boosts); mon.transformed_into = other.id; }
  }
  else if (["-start", "-singleturn", "-singlemove", "-end"].includes(type) && mon) {
    const name = id(p[3].replace(/^move: /, ""));
    const key = /^perish[0-3]$/.test(name) ? "perishsong" : name;
    if (type === "-end") delete mon.volatiles[key];
    else mon.volatiles[key] = {started_turn: k.turn, lifetime: type === "-singleturn" ? "singleturn" : "until-public-end-or-switch",
      remaining_range: /^perish[0-3]$/.test(name) ? [Number(name.slice(-1)), Number(name.slice(-1))] : [null, null], evidence: fields};
    if (name === "typechange") mon.types = p[4].split("/");
    if (name === "typeadd") mon.types = [...new Set([...(mon.types || []), p[4]])];
  } else if (["-sidestart", "-sideend"].includes(type)) {
    const relative = p[2].slice(0, 2) === owner ? "ally" : "foe", name = id(p[3].replace(/^move: /, ""));
    if (type === "-sideend") delete k.side_conditions[relative][name];
    else k.side_conditions[relative][name] = duration(p[3], k.turn, "side");
  } else if (type === "-swapsideconditions") {
    [k.side_conditions.ally, k.side_conditions.foe] = [k.side_conditions.foe, k.side_conditions.ally];
  } else if (["-fieldstart", "-fieldend"].includes(type)) {
    const name = id(p[2].replace(/^move: /, ""));
    if (/terrain$/.test(name)) k.field.terrain = type === "-fieldend" ? null : duration(p[2], k.turn, "terrain");
    else if (type === "-fieldend") delete k.field.conditions[name];
    else k.field.conditions[name] = duration(p[2], k.turn, "field");
  } else if (type === "-weather" && !p.includes("[upkeep]")) {
    k.field.weather = p[2] === "none" ? null : duration(p[2], k.turn, "weather");
    // Older-generation indefinite weather is not assumed in this contract.
  } else if (type === "upkeep") {
    const counters = [k.field.weather, k.field.terrain, ...Object.values(k.field.conditions),
      ...Object.values(k.side_conditions.ally), ...Object.values(k.side_conditions.foe)];
    for (const c of counters.filter(Boolean)) { c.elapsed_upkeeps++; c.remaining_range = c.remaining_range.map(v => v === null ? null : Math.max(0, v - 1)); }
    for (const key of [...k.active.ally, ...k.active.foe].filter(Boolean)) {
      const m = k.creatures[key]; if (m.status) m.status_elapsed_upkeeps = (m.status_elapsed_upkeeps || 0) + 1;
    }
  }
  // Abilities/items are also publicly revealed in protocol annotations.
  if (mon) mon.status_remaining_range = mon.status === "" ? [0, 0] : [null, null];
  if (mon && ["-activate", "-block"].includes(type)) {
    const direct = /^(ability|item): (.*)$/.exec(p[3] || "");
    if (direct) reveal(k, mon, direct[1], {known: true, value: id(direct[2])}, fields);
  }
  if (mon && type === "-mega") reveal(k, mon, "item", {known: true, value: id(p[4])}, fields);
  for (let i = 2; i < p.length; i++) {
    const annotation = /^\[from\] (ability|item): (.*)$/.exec(p[i]);
    if (!annotation) continue;
    const of = p.find(v => v.startsWith("[of] "));
    const source = of ? (/^\[of\] (p[12]): \1$/.test(of) ? null : entity(k, of.slice(5), owner)?.mon) : mon;
    if (source) reveal(k, source, annotation[1], {known: true, value: id(annotation[2])}, fields);
  }
}
function update(env) {
  const lines = env.battle.log;
  for (let i = env.cursor; i < lines.length; i++) {
    if (lines[i].startsWith("|split|")) {
      const owner = lines[i].slice(7);
      env.knowledge.forEach((k, j) => ingest(k, lines[i + (owner === `p${j + 1}` ? 1 : 2)] || "", `p${j + 1}`, env.battle.dex));
      i += 2;
    } else env.knowledge.forEach((k, j) => ingest(k, lines[i], `p${j + 1}`, env.battle.dex));
  }
  env.cursor = lines.length;
}
function observation(env, sideIndex) {
  const k = env.knowledge[sideIndex], side = env.battle.sides[sideIndex], req = side.activeRequest;
  const own = env.rosters[sideIndex].map(r => {
    const p = side.pokemon.find(p => env.idFor(sideIndex, p) === r.id);
    const current = p?.getSwitchRequestData();
    const set = {species: r.set.species, item: r.set.item, ability: r.set.ability, moves: r.set.moves,
      nature: r.set.nature, gender: r.set.gender || "", level: r.set.level, ivs: r.set.ivs,
      stat_system: "champions_points", points: r.set.evs};
    return {roster_id: r.id, set, brought: env.previewDone ? !!p : null,
      active_slot: p?.isActive ? side.active.indexOf(p) : null,
      hp: current ? {hp: p.hp, max_hp: p.maxhp} : {hp: r.initial_hp, max_hp: r.initial_hp},
      status: current ? p.status : "", status_remaining_range: p?.status ? [null, null] : [0, 0], stats: current?.stats || r.initial_stats,
      item: p?.item ?? r.set.item, ability: p?.ability ?? r.set.ability,
      moves: p ? p.moveSlots.map(m => ({id: m.id, pp: m.pp, max_pp: m.maxpp})) : r.initial_moves};
  });
  const obs = {schema: "observation-v1", information_mode: env.mode, turn: k.turn,
    own, public: copy(k), own_menu: req?.active ? copy(req.active) : null,
    open_team_sheet: env.mode === "ots" ? env.sheets[1 - sideIndex] : null,
    terminal: env.battle.ended ? {outcome: !env.battle.winner ? "tie" : env.battle.winner === `p${sideIndex + 1}` ? "win" : "loss"} : null};
  delete obs.public.aliases;
  if (env.mode === "perfect_information_diagnostic") obs.diagnostic_truth = env.battle.toJSON();
  return copy(obs);
}
module.exports = {id, hp, initial, update, observation};
