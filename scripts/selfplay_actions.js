"use strict";

// Request-slot codec v2. Existing 0..106 block arithmetic is retained; Mega X/Y
// require two additional blocks. This is not an old alphabetical-policy ABI.
const SIZE = 147;
const BLOCKS = {none: 7, mega: 27, zmove: 47, dynamax: 67, tera: 87, megax: 107, megay: 127};
const copy = x => JSON.parse(JSON.stringify(x));
function encode(a) {
  if (!Number.isInteger(a.actor_slot) || ![0, 1].includes(a.actor_slot)) throw Error("Bad actor slot");
  if (a.kind === "pass") return 0;
  if (a.kind === "switch" && /^r[0-5]$/.test(a.roster_id)) return 1 + Number(a.roster_id.slice(1));
  if (a.kind === "move" && a.move_slot >= 1 && a.move_slot <= 4 &&
      Number.isInteger(a.move_slot) && Number.isInteger(a.target) && Math.abs(a.target) <= 2 &&
      Object.hasOwn(BLOCKS, a.mechanic)) return BLOCKS[a.mechanic] + (a.move_slot - 1) * 5 + a.target + 2;
  throw Error("Unencodable semantic action");
}
function decode(code, actor_slot, moves = []) {
  if (!Number.isInteger(code) || code < 0 || code >= SIZE || ![0, 1].includes(actor_slot)) throw Error("Bad action code/actor slot");
  if (!code) return {kind: "pass", actor_slot};
  if (code < 7) return {kind: "switch", actor_slot, roster_id: `r${code - 1}`};
  const block = Math.floor((code - 7) / 20), offset = (code - 7) % 20;
  const a = {kind: "move", actor_slot, move_slot: Math.floor(offset / 5) + 1,
    target: offset % 5 - 2, mechanic: Object.keys(BLOCKS)[block]};
  if (moves[a.move_slot - 1]) a.move_id = moves[a.move_slot - 1].id;
  return a;
}
function permutations(xs, k) {
  if (!k) return [[]];
  return xs.flatMap((x, i) => permutations(xs.filter((_, j) => j !== i), k - 1).map(p => [x, ...p]));
}
function request(env, sideIndex) {
  const side = env.battle.sides[sideIndex], req = side.activeRequest;
  const base = {schema: "decision-request-v2", codec: "request-slot-v2", codec_size: SIZE,
    decision_id: `${env.revisions[sideIndex]}`, phase: "wait", requires_action: false};
  if (env.battle.ended) return {...base, phase: "terminal"};
  if (!req || req.wait) return base;
  if (req.teamPreview) {
    const n = req.maxChosenTeamSize || req.side.pokemon.length;
    return {...base, phase: "preview", requires_action: true,
      preview_orders: permutations(env.rosters[sideIndex].map(p => p.id), n)};
  }
  const force = req.forceSwitch || [false, false];
  // All bench/active identity and health data here belong to the requesting side.
  const own = req.side.pokemon;
  const reviving = own.some(p => p.reviving);
  const bench = own.map((p, i) => ({p, i, id: env.idFor(sideIndex, side.pokemon[i])}))
    .filter(x => (reviving || !x.p.active) && (/ fnt$/.test(x.p.condition) === reviving));
  const forcedCount = force.filter(Boolean).length;
  const requiredSwitches = Math.min(forcedCount, bench.length);
  const slots = [0, 1].map(slot => {
    const result = [], add = a => { const action = {...a, actor_slot: slot}; result.push({...action, code: encode(action)}); };
    if (req.forceSwitch) {
      if (!force[slot] || forcedCount > bench.length) add({kind: "pass"});
      if (force[slot]) for (const b of bench) add({kind: "switch", roster_id: b.id});
      return result;
    }
    const active = req.active[slot];
    if (!active || / fnt$/.test(own[slot]?.condition || "") || own[slot]?.commanding) {
      add({kind: "pass"}); return result;
    }
    if (!active.trapped) for (const b of bench) add({kind: "switch", roster_id: b.id});
    for (const [i, move] of active.moves.entries()) {
      if (move.disabled || move.pp === 0) continue;
      const targetType = move.target;
      // Only geometric request legality: never inspect a foe's health, immunity,
      // moves, stats, hidden trapping, or pending choice.
      const targets = env.battle.actions.targetTypeChoices(targetType) ? [-2, -1, 1, 2]
        .filter(t => env.battle.validTargetLoc(t, side.active[slot], targetType)) : [0];
      const mechanics = ["none"];
      if (active.canMegaEvo) mechanics.push("mega");
      if (active.canMegaEvoX) mechanics.push("megax");
      if (active.canMegaEvoY) mechanics.push("megay");
      if (active.canTerastallize) mechanics.push("tera");
      if (active.canZMove || active.canDynamax || active.canUltraBurst) throw Error("Unsupported request mechanic: requires a versioned contract");
      for (const mechanic of mechanics) for (const target of targets) add({kind: "move", move_slot: i + 1,
        move_id: move.id, target, mechanic});
    }
    return result;
  });
  const pairs = [];
  for (const a of slots[0]) for (const b of slots[1]) {
    if (a.kind === "switch" && b.kind === "switch" && a.roster_id === b.roster_id) continue;
    if ([a, b].filter(x => /^mega/.test(x.mechanic || "")).length > 1) continue;
    if ([a, b].filter(x => x.mechanic === "tera").length > 1) continue;
    if (req.forceSwitch && [a, b].filter(x => x.kind === "switch").length !== requiredSwitches) continue;
    pairs.push([a.code, b.code]);
  }
  if (!pairs.length) throw Error("Reference request has no feasible joint choice; no fallback pass is permitted");
  const first = Array(SIZE).fill(false), conditional = {};
  for (const [a, b] of pairs) { first[a] = true; (conditional[a] ||= []).push(b); }
  return {...base, phase: req.forceSwitch ? (side.active.some(p => p && !p.fainted && p.switchFlag) ? "pivot" : "replacement") : "move",
    requires_action: true, slots, legal_pairs: pairs, first_action_mask: first,
    conditional_second_actions: conditional};
}
function command(env, sideIndex, dto, choice) {
  if (!choice || choice.decision_id !== dto.decision_id) throw Error("Missing or stale decision id");
  if (dto.phase === "preview") {
    if (!Array.isArray(choice.order) || !dto.preview_orders.some(o => JSON.stringify(o) === JSON.stringify(choice.order))) throw Error("Illegal preview order");
    return "team " + choice.order.map(id => env.battle.sides[sideIndex].pokemon.findIndex(p => env.idFor(sideIndex, p) === id) + 1).join("");
  }
  if (!Array.isArray(choice.codes) || !dto.legal_pairs.some(p => p[0] === choice.codes[0] && p[1] === choice.codes[1]) || choice.codes.length !== 2) throw Error("Illegal joint action");
  return choice.codes.map((code, slot) => {
    const a = dto.slots[slot].find(x => x.code === code);
    if (a.kind === "pass") return "pass";
    if (a.kind === "switch") return "switch " + (env.battle.sides[sideIndex].pokemon.findIndex(p => env.idFor(sideIndex, p) === a.roster_id) + 1);
    return `move ${a.move_slot}${a.target ? ` ${a.target}` : ""}${a.mechanic === "none" ? "" : ` ${a.mechanic}`}`;
  }).join(", ");
}
module.exports = {SIZE, BLOCKS, copy, encode, decode, request, command};
