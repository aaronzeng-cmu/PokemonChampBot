"use strict";
// Executable adversarial fixtures. Truth mutations are fixture setup only and
// are recorded separately from unmodified preview-to-terminal game evidence.
const assert = require("assert/strict");
const fs = require("fs");
const A = require("./selfplay_actions");
const K = require("./selfplay_knowledge");
const {ReferenceBattle, loadEngine} = require("./selfplay_reference_env");
function canonical(s) {
  if (Array.isArray(s)) return s.map(canonical);
  if (s && typeof s === "object") return Object.fromEntries(Object.keys(s).sort().map(k => [k, canonical(s[k])]));
  return s;
}
function normalized(s) { return require("crypto").hash("sha256", JSON.stringify(canonical(s)).replace(/\|t:\|\d+/g, "|t:|TIME")); }
function first(v) {
  const r = v.request;
  if (!r.requires_action) return null;
  return r.phase === "preview" ? {decision_id: r.decision_id, order: r.preview_orders[0]} : {decision_id: r.decision_id, codes: r.legal_pairs[0]};
}
function select(v, predicate) {
  const r = v.request, pair = r.legal_pairs.find(p => predicate(p.map((c, i) => r.slots[i].find(a => a.code === c))));
  assert(pair, "Requested fixture joint action is available");
  return {decision_id: r.decision_id, codes: pair};
}
function move(v, names, targets = [1, 1]) {
  return select(v, as => as.every((a, i) => a.kind === "move" && a.move_id === names[i] && a.mechanic === "none" && (a.target === 0 || a.target === targets[i])));
}
function runSuite(Sim, config) {
  const passed = [], fixtures = [];
  const check = (name, fn) => { try { fn(); passed.push(name); } catch (error) { error.message = `${name}: ${error.message}`; throw error; } };
  const fresh = (mode = "cts") => new ReferenceBattle(Sim, {...config, information_mode: mode});
  const preview = e => e.step(e.views().map(first));
  const record = (name, e, extra = {}) => fixtures.push({name, setup: "trusted-fixture-only; not an unmodified full game", snapshot: e.snapshot(), views: e.views(), ...extra});
  const refresh = e => { e.battle.makeRequest("move"); e.revisions = e.revisions.map(x => x + 1); K.update(e); };
  check("codec-all-codes-both-slots", () => {
    for (let slot = 0; slot < 2; slot++) for (let c = 0; c < A.SIZE; c++) assert.equal(A.encode(A.decode(c, slot)), c);
    assert.throws(() => A.encode({kind: "pass", actor_slot: 2}));
  });
  check("preview-cts-ots-and-explicit-diagnostic", () => {
    for (const mode of ["cts", "ots"]) {
      const e = fresh(mode), v = e.view(0);
      assert.equal(v.request.preview_orders.length, 360);
      assert.equal(v.observation.public.preview.foe.length, 6);
      assert.equal(v.observation.own.every(p => p.brought === null), true);
      assert(!("diagnostic_truth" in v.observation));
      const sheet = v.observation.open_team_sheet;
      if (mode === "cts") assert.equal(sheet, null);
      else {
        assert.equal(sheet.length, 6);
        assert(sheet.every(p => JSON.stringify(Object.keys(p).sort()) === JSON.stringify(["ability", "gender", "item", "level", "moves", "nature", "species"])));
      }
      record(`preview-${mode}`, e); preview(e);
      assert.equal(e.view(0).observation.own.filter(p => p.brought).length, 4);
      assert.equal(Object.values(e.view(0).observation.public.creatures).filter(p => p.side === "foe").length, 2);
    }
    assert(fresh("perfect_information_diagnostic").view(0).observation.diagnostic_truth);
  });
  check("joint-feasibility-reference-choice-validation", () => {
    const e = fresh(); preview(e); const root = e.snapshot();
    for (const side of [0, 1]) {
      const r = e.view(side).request;
      assert(r.first_action_mask.some(Boolean));
      r.first_action_mask.forEach((yes, i) => assert.equal(yes, !!r.conditional_second_actions[i]?.length));
      for (const pair of r.legal_pairs) {
        const fork = fresh(); fork.restore(root);
        const command = A.command(fork, side, r, {decision_id: r.decision_id, codes: pair});
        assert(fork.battle.sides[side].choose(command), command);
        assert(fork.battle.sides[side].isChoiceDone(), command);
      }
    }
    record("ordinary-move", e);
  });
  check("snapshot-siblings-errors-and-reference-public-event-parity", () => {
    const e = fresh(); preview(e); const root = e.snapshot(), initial = normalized(root);
    e.restore(root); assert.equal(normalized(e.snapshot()), initial);
    const views = e.views(), choices = views.map(first);
    const reference = Sim.Battle.fromJSON(A.copy(root.battle));
    const commands = views.map((v, i) => A.command(e, i, v.request, choices[i]));
    reference.sides.forEach((side, i) => assert(side.choose(commands[i]))); reference.commitChoices();
    e.step(choices);
    assert.equal(normalized(e.battle.log), normalized(reference.log));
    const sibling = normalized(e.snapshot());
    e.restore(root); e.step(choices); assert.equal(normalized(e.snapshot()), sibling);
    e.restore(root);
    assert.throws(() => e.step([{decision_id: "stale", codes: [0, 0]}, choices[1]]));
    assert.equal(normalized(e.snapshot()), initial);
    e.restore(root); assert.equal(normalized(root), initial);
    assert.throws(() => e.resolve_complete_turn(choices, () => { throw Error("fixture failure"); }, ""));
    // Error rollback through a real pivot is covered below; ordinary turn may
    // have no continuation to invoke, so force the validation error separately.
  });
  check("hidden-sets-stats-hp-rng-choice-order-no-leak-cts-ots", () => {
    for (const mode of ["cts", "ots"]) {
      const e = fresh(mode); preview(e); const before = normalized(e.view(0));
      const side = e.battle.sides[1], hidden = side.pokemon[2];
      hidden.set.evs = {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}; hidden.set.nature = "Serious";
      hidden.set.moves = ["splash"]; hidden.moveSlots[0].pp = 0; hidden.hp = 1; hidden.maxhp += 100;
      hidden.storedStats.spe += 999; hidden.ability = "pressure"; hidden.item = "leftovers";
      side.active[0].ability = "waterabsorb"; side.active[0].types = ["Ghost"]; side.active[0].hp = 1;
      e.battle.prng = new Sim.PRNG([9, 8, 7, 6]);
      side.choose(A.command(e, 1, e.view(1).request, first(e.view(1))));
      [side.pokemon[2], side.pokemon[3]] = [side.pokemon[3], side.pokemon[2]];
      side.pokemon.forEach((p, i) => { p.position = i; });
      assert.equal(normalized(e.view(0)), before);
      // A later actual public reveal must change persistent knowledge.
      e.battle.add("-ability", side.active[0], "Pressure"); K.update(e);
      assert.notEqual(normalized(e.view(0)), before);
      assert.equal(Object.values(e.view(0).observation.public.creatures).find(p => p.side === "foe").ability.value, "pressure");
      record(`privacy-${mode}`, e);
    }
  });
  check("reference-side-slot-and-roster-permutations-with-explicit-targets", () => {
    const e = fresh(); preview(e);
    const root = e.snapshot(), side = e.battle.sides[0];
    const original = move(e.view(0), ["leafstorm", "shadowball"], [-2, 2]);
    assert(side.choose(A.command(e, 0, e.view(0).request, original)));
    assert.equal(side.choice.actions[0].pokemon.set.name, "r0"); assert.equal(side.choice.actions[0].targetLoc, -2);
    assert.equal(side.choice.actions[1].targetLoc, 2);
    e.restore(root);
    // Swap both active slots on both sides. Relative target -2 becomes -1;
    // foe +2 becomes +1; the move actor itself changes from slot 0 to slot 1.
    for (const s of e.battle.sides) {
      [s.pokemon[0], s.pokemon[1]] = [s.pokemon[1], s.pokemon[0]];
      [s.active[0], s.active[1]] = [s.active[1], s.active[0]];
      s.pokemon.forEach((p, i) => { p.position = i; });
    }
    refresh(e);
    const swapped = move(e.view(0), ["shadowball", "leafstorm"], [1, -1]);
    assert(e.battle.sides[0].choose(A.command(e, 0, e.view(0).request, swapped)));
    assert.equal(e.battle.sides[0].choice.actions[1].pokemon.set.name, "r0");
    assert.equal(e.battle.sides[0].choice.actions[1].targetLoc, -1);
    assert.equal(e.battle.sides[0].choice.actions[0].targetLoc, 1);
    record("explicit-slot-target-remap", e);
    // Reindex input rosters, remap the ordered preview selection, and reverse
    // p1/p2. Do not assert RNG damage or execution tie order is invariant.
    const perm = [5, 4, 3, 2, 1, 0];
    const flipped = new ReferenceBattle(Sim, {...config, teams: config.teams.slice().reverse().map(t => perm.map(i => t[i]))});
    flipped.step(flipped.views().map(v => ({decision_id: v.request.decision_id, order: ["r5", "r4", "r3", "r2"]})));
    assert.deepEqual(flipped.battle.sides[1].active.map(p => p.species.id), root.battle.sides[0].pokemon.slice(0, 2).map(p => K.id(p.set.species)));
    assert.deepEqual(flipped.battle.sides[0].active.map(p => p.species.id), root.battle.sides[1].pokemon.slice(0, 2).map(p => K.id(p.set.species)));
    const chosen = move(flipped.view(1), ["leafstorm", "shadowball"], [-2, 2]);
    assert(flipped.battle.sides[1].choose(A.command(flipped, 1, flipped.view(1).request, chosen)));
    assert.equal(flipped.battle.sides[1].choice.actions[0].targetLoc, -2);
    assert.equal(flipped.battle.sides[1].choice.actions[1].targetLoc, 2);
    record("side-and-input-roster-permutation", flipped);
  });
  check("hidden-trapping-correction-is-private-and-atomic", () => {
    const e = fresh(); preview(e);
    const p = e.battle.sides[0].active[1]; p.trapped = "hidden";
    const req = e.battle.sides[0].activeRequest.active[1]; delete req.trapped; req.maybeTrapped = true;
    const before = e.snapshot(), foe = normalized(e.view(1));
    const choices = [select(e.view(0), as => as[0].kind === "move" && as[1].kind === "switch"), first(e.view(1))];
    const result = e.step(choices);
    assert.equal(result.accepted, false); assert.equal(result.rejection.side, 0);
    assert.equal(normalized(e.view(1)), foe); assert.equal(normalized(e.battle.toJSON()), normalized(before.battle));
    assert.equal(e.view(0).observation.own_menu[1].trapped, true);
    assert(e.view(0).request.slots[1].every(a => a.kind !== "switch"));
    const snap = e.snapshot(); e.restore(snap); assert.equal(normalized(e.snapshot()), normalized(snap));
    record("trapping-private-request-correction", e, {result});
  });
  check("double-ko-double-replacement-and-one-bench-shortage", () => {
    const e = fresh(); preview(e);
    for (const p of e.battle.sides[0].active) { p.hp = 0; e.battle.faint(p); }
    e.battle.faintMessages(); e.battle.sides[0].active.forEach(p => { p.switchFlag = true; }); e.battle.makeRequest("switch"); K.update(e);
    assert.equal(e.view(0).request.phase, "replacement"); assert.equal(e.view(1).request.phase, "wait");
    assert(e.view(0).request.legal_pairs.every(pair => pair[0] > 0 && pair[1] > 0 && pair[0] !== pair[1]));
    record("simultaneous-double-ko-replacement", e);
    e.battle.sides[0].pokemon[3].hp = 0; e.battle.sides[0].pokemon[3].fainted = true; e.battle.makeRequest("switch");
    const r = e.view(0).request; assert(r.legal_pairs.every(p => p.filter(c => c === 0).length === 1));
    record("double-replacement-one-bench", e);
    e.step(e.views().map(first));
    assert.equal(e.view(0).request.phase, "move");
    const passes = e.view(0).request.slots.filter(s => s.length === 1 && s[0].kind === "pass"); assert.equal(passes.length, 1);
  });
  check("single-replacement-in-either-slot", () => {
    for (const slot of [0, 1]) {
      const e = fresh(); preview(e);
      e.battle.faint(e.battle.sides[0].active[slot]); e.battle.faintMessages();
      e.battle.sides[0].active[slot].switchFlag = true; e.battle.makeRequest("switch"); K.update(e);
      assert.equal(e.view(0).request.phase, "replacement"); assert.equal(e.view(1).request.phase, "wait");
      assert(e.view(0).request.slots[1 - slot].every(a => a.kind === "pass"));
      assert(e.view(0).request.slots[slot].every(a => a.kind === "switch"));
      record(`single-replacement-slot-${slot}`, e); e.step(e.views().map(first));
      assert.equal(e.view(0).request.phase, "move");
    }
  });
  check("no-bench-struggle-recharge-and-no-fabricated-pass", () => {
    const e = fresh(); preview(e);
    e.battle.sides[0].pokemon.slice(2).forEach(p => { p.hp = 0; p.fainted = true; });
    e.battle.sides[0].active[0].moveSlots.forEach(m => { m.pp = 0; }); refresh(e);
    assert(e.view(0).request.slots[0].every(a => a.kind === "move" && a.move_id === "struggle"));
    assert(e.view(0).request.slots[1].every(a => a.kind === "move"));
    record("no-bench-struggle", e);
    e.battle.sides[0].active[1].addVolatile("mustrecharge"); refresh(e);
    assert(e.view(0).request.slots[1].every(a => a.kind === "move" && a.move_id === "recharge"));
    record("recharge", e); e.step(e.views().map(first));
  });
  // Use legal donor teams selected by the Python runner to witness actual
  // move interactions; fixture mutations only select HP/speed to reach edges.
  if (config.pivot_teams) check("pivot-before-queued-move-and-explicit-continuation-rollback", () => {
    const e = new ReferenceBattle(Sim, {...config, teams: config.pivot_teams}); preview(e);
    // Ensure pivot actor is first on its side via corpus witness preview order.
    const p = e.battle.sides[0].active[0]; assert(p.moves.includes("uturn"));
    p.storedStats.spe = 9999; e.battle.sides.flatMap(s => s.pokemon).forEach(p => { p.hp = p.maxhp = 9999; }); refresh(e);
    const choose = v => select(v, as => as.every((a, i) => a.kind === "move" && a.mechanic === "none" && (i !== 0 || a.move_id === "uturn")));
    const choices = [choose(e.view(0)), select(e.view(1), as => as.every(a => a.kind === "move" && a.mechanic === "none"))];
    const root = e.snapshot(); const result = e.step(choices);
    assert.equal(e.view(0).request.phase, "pivot"); assert.equal(e.view(1).request.phase, "wait");
    assert(e.battle.queue.list.some(a => a.choice === "move")); record("pivot-before-later-queued-move", e, {result});
    e.restore(root); assert.throws(() => e.resolve_complete_turn(choices, () => { throw Error("policy error"); }, "throws"));
    assert.equal(normalized(e.snapshot()), normalized(root));
    const resolved = e.resolve_complete_turn(choices, first, "fixture-first-legal-v1");
    assert(resolved.continuation.length >= 1); assert.equal(resolved.completed_turns, 1); assert.equal(e.battle.turn, 2);
    record("complete-turn-with-continuation", e, {continuation: resolved.continuation});
  });
  check("residual-terminal-reward-and-persistent-bench-revelation", () => {
    const e = fresh(); preview(e);
    const side = e.battle.sides[0]; side.pokemonLeft = 2;
    side.pokemon.slice(2).forEach(p => { p.hp = 0; p.fainted = true; });
    side.active.forEach(p => { p.addVolatile("perishsong"); p.volatiles.perishsong.duration = 1; }); refresh(e);
    record("before-terminal-residual", e);
    const result = e.step(e.views().map(v => move(v, ["protect", "protect"])));
    assert.equal(e.battle.ended, true); assert(e.views().every(v => v.request.phase === "terminal"));
    assert.deepEqual(result.rewards, [-1, 1]); assert.equal(result.completed_turns, 1);
    assert(e.knowledge.every(k => k.events.some(x => x.type === "faint")));
    const before = normalized(e.snapshot()); assert.throws(() => e.step([null, null]));
    assert.equal(normalized(e.snapshot()), before); e.advance_until_decision(); assert.equal(e.rewardDelivered, true);
    record("terminal-during-residual", e, {result});
  });
  check("actual-spread-double-ko-single-replacement-and-bench-memory", () => {
    const e = fresh(); preview(e);
    e.battle.sides[0].active[1].storedStats.spe = 9999;
    e.battle.sides[1].active.forEach(p => { p.hp = 1; }); refresh(e);
    const actions = [move(e.view(0), ["ragepowder", "icywind"]),
      select(e.view(1), as => as.every(a => a.kind === "move" && a.mechanic === "none" && a.move_id !== "protect"))];
    e.step(actions);
    assert(e.knowledge.every(k => k.events.filter(e => e.type === "turn").every(e => Number(e.fields[0]) === e.turn)));
    assert.equal(e.view(1).request.phase, "replacement");
    assert.equal(e.battle.sides[1].active.filter(p => p.fainted).length, 2);
    record("actual-spread-double-ko", e);
    e.step(e.views().map(first));
    assert.equal(e.view(1).request.phase, "move");
    assert.equal(Object.values(e.knowledge[0].creatures).filter(p => p.side === "foe").length, 4);
    const v = e.view(0); const choice = select(v, as => as[0].kind === "switch" && as[1].kind === "move");
    const known = A.copy(e.knowledge[1].creatures["foe:seen0"]);
    e.step([choice, select(e.view(1), as => as.every(a => a.kind === "move" && a.mechanic === "none"))]);
    assert.equal(e.knowledge[1].creatures["foe:seen0"].species, known.species);
    assert.deepEqual(e.knowledge[1].creatures["foe:seen0"].moves, known.moves);
    record("persistent-revealed-bench", e);
  });
  check("hp-uncertainty-and-public-counters-not-hidden-durations", () => {
    assert.deepEqual(K.hp("50/100y").fraction_interval, [.5, .5]);
    assert.deepEqual(K.hp("50/100g").fraction_interval, [.5, .51]);
    assert.deepEqual(K.hp("1/100").fraction_interval, [0, .02]);
    const e = fresh(); preview(e);
    e.battle.add("-weather", "RainDance"); e.battle.add("-fieldstart", "move: Trick Room");
    e.battle.add("-sidestart", "p1: p1", "move: Tailwind"); e.battle.add("-sidestart", "p2: p2", "move: Reflect");
    K.update(e);
    const v = e.view(0); assert.deepEqual(v.observation.public.field.weather.remaining_range, [5, 8]);
    assert.deepEqual(v.observation.public.field.conditions.trickroom.remaining_range, [5, 5]);
    e.battle.field.weatherState.duration = 37; assert.deepEqual(e.view(0), v);
    e.battle.add("upkeep"); K.update(e);
    assert.deepEqual(e.view(0).observation.public.side_conditions.ally.tailwind.remaining_range, [3, 3]);
    assert.deepEqual(e.view(1).observation.public.side_conditions.ally.reflect.remaining_range, [4, 7]);
    record("public-duration-intervals", e);
  });
  if (config.observation_cases) {
    const extra = require("./selfplay_observation_checks").runSuite(Sim, config, {first, select, move, normalized});
    passed.push(...extra.passed); fixtures.push(...extra.fixtures);
  }
  return {schema_version: 1, passed, count: passed.length, fixtures};
}
if (require.main === module) {
  const config = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
  const report = runSuite(loadEngine(process.argv[2]), config);
  if (process.argv[4]) fs.writeFileSync(process.argv[4], JSON.stringify(report, null, 2) + "\n");
  process.stdout.write(JSON.stringify({passed: report.passed, count: report.count, fixture_count: report.fixtures.length}) + "\n");
}
module.exports = {runSuite, first, select, move, normalized};
