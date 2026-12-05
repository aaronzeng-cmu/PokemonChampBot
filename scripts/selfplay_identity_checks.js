"use strict";
// Real review reproduction plus explicitly labelled prior-revelation fixtures.
const assert = require("assert/strict");
const {ReferenceBattle} = require("./selfplay_reference_env");
const K = require("./selfplay_knowledge");
function runSuite(Sim, config, helpers, Oracle = ReferenceBattle) {
  const {move, select, normalized} = helpers;
  const fixtures = [];
  const witness = config.observation_cases.illusion_identity;
  assert(witness, "Explicit sealed Illusion/Sash review witness required");
  const enemy = config.teams[0];
  const order = [enemy.findIndex(s => s.species === "kingambit"), enemy.findIndex(s => s.species === "gengar")];
  assert(order.every(i => i >= 0));
  const foes = [...order.map(i => enemy[i]), ...enemy.filter((_, i) => !order.includes(i))];
  for (const actor of [0, 1]) for (const mode of ["cts", "ots"]) for (const prior of [false, true, "bench"]) {
    const teams = [witness.sets, foes]; if (actor) teams.reverse();
    const e = new Oracle(Sim, {...config, teams, information_mode: mode});
    const choose = (self, other) => actor ? [other, self] : [self, other];
    const protect = () => move(e.view(1 - actor), ["protect", "protect"]);
    const seen = () => { const k = e.view(1 - actor).observation.public; return k.creatures[k.active.foe[0]]; };
    const stable = () => { const s = e.snapshot(); e.restore(s); assert.equal(normalized(e.snapshot()), normalized(s)); };
    if (prior === "bench") {
      // Earlier slotless public evidence also survives, even without an
      // earlier active appearance. These are explicit protocol fixtures.
      const source = e.battle.sides[actor].pokemon[3];
      e.battle.add("-item", source, "Choice Scarf");
      e.battle.add("-ability", source, "Adaptability"); K.update(e);
    }
    e.step(e.views().map((v, i) => ({decision_id: v.request.decision_id,
      order: i === actor && prior === true ? ["r3", "r1", "r2", "r0"] : ["r0", "r1", "r2", "r3"]})));
    if (prior === true) {
      // Actual teammate and actual legal move, before the deceptive entry.
      assert.equal(seen().species, "Basculegion");
      e.step(choose(move(e.view(actor), ["aquajet", "protect"]), protect()));
      const source = e.battle.sides[actor].active[0];
      // Explicit public-protocol fixture: earlier item/ability observations.
      // This is never counted as an unmodified full game.
      e.battle.add("-item", source, "Choice Scarf");
      e.battle.add("-ability", source, "Adaptability"); K.update(e);
      assert.equal(seen().item.value, "choicescarf");
      e.step(choose(select(e.view(actor), as => as[0].kind === "switch" && as[0].roster_id === "r0" && as[1].move_id === "protect"), protect()));
    }
    assert(e.battle.sides[actor].active[0].illusion);
    assert.equal(seen().species, "Basculegion");
    if (prior) {
      e.battle.add("-ability", e.battle.sides[actor].active[0], "Illusion"); K.update(e);
      assert.equal(seen().ability.value, "illusion");
    }
    const oldKey = e.knowledge[1 - actor].active.foe[0], before = e.snapshot();
    const choices = () => choose(move(e.view(actor), ["nastyplot", "protect"]), move(e.view(1 - actor), ["kowtowcleave", "protect"]));
    e.step(choices());
    const zoroark = seen(), key = e.knowledge[1 - actor].active.foe[0];
    assert.equal(zoroark.species, "Zoroark-Hisui");
    assert(e.battle.log.some(s => s.includes("|-enditem|") && s.includes("Focus Sash")));
    assert.deepEqual(zoroark.item, {known: true, value: "", revealed: "focussash"});
    assert(zoroark.moves.includes("nastyplot")); assert(!zoroark.moves.includes("aquajet"));
    assert(zoroark.hp.fraction > 0); assert.equal(zoroark.hp.exact, null);
    const old = e.knowledge[1 - actor].creatures[oldKey];
    assert.equal(old.reconciled_to, key); assert(!old.moves.includes("nastyplot"));
    assert.equal(old.brought_evidence, prior ? "public-appearance" : "reconciled-appearance");
    assert(old.identity_corrections.at(-1).event_indices.length >= 2);
    assert(zoroark.identity_evidence.every(row => row.appearance === zoroark.appearance));
    if (prior) {
      assert.equal(old.moves.includes("aquajet"), prior === true); assert.equal(old.item.value, "choicescarf");
      assert.equal(old.ability.value, "adaptability"); assert.equal(zoroark.ability.value, "illusion");
    } else assert.equal(old.item.known, false);
    const after = e.snapshot(); stable(); e.restore(before); e.step(choices());
    assert.equal(normalized(e.snapshot()), normalized(after)); stable();
    const history = JSON.stringify(e.knowledge[1 - actor].events);
    e.step(choose(select(e.view(actor), as => as[0].kind === "switch" && as[0].roster_id === "r3" && as[1].move_id === "protect"), protect()));
    const genuine = seen(); assert.equal(genuine.species, "Basculegion");
    assert(!genuine.moves.includes("nastyplot")); assert.notEqual(genuine.item.revealed, "focussash");
    if (prior) { assert.equal(genuine.moves.includes("aquajet"), prior === true); assert.equal(genuine.item.value, "choicescarf"); }
    else { assert.deepEqual(genuine.moves, []); assert.equal(genuine.item.known, false); }
    assert.equal(JSON.stringify(e.knowledge[1 - actor].events.slice(0, JSON.parse(history).length)), history);
    stable(); fixtures.push({name: `illusion-identity-player-${actor}-${mode}-prior-${prior}`,
      setup: prior === "bench" ? "explicit earlier slotless public item/ability fixture and real damaging reveal/switch" : prior ? "legal earlier teammate/move and switches; explicitly injected public item/ability revelations" : "unmodified legal review sequence",
      witness_team_id: witness.team_id, before, after, final: e.snapshot(), views: e.views()});
  }
  return {passed: ["illusion-appearance-evidence-reattribution"], fixtures};
}
module.exports = {runSuite};
