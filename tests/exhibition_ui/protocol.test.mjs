import test from "node:test";
import assert from "node:assert/strict";
import { createBattleState, applyLine, applyLines } from "../../web/exhibition/js/protocol.js";

function battle() {
  const state = createBattleState({ mySide: "p2", sheetMode: "cts" });
  applyLines(state, [
    "|switch|p1a: r3|Pikachu, L50|100/100",
    "|switch|p1b: r1|Mudkip, L50|53/100",
    "|switch|p2a: r0|Ditto, L50|171/191",
    "|switch|p2b: r2|Eevee, L50|120/140",
  ]);
  return state;
}

test("move targets resolve spread locations at the time of the line, including misses", () => {
  const state = battle();
  const line = "|move|p2b: r2|Rock Slide|p1b: r1|[spread] p1a,p1b|[miss]|[still]|[from] move: Sleep Talk";
  const [event] = applyLine(state, line);
  assert.deepEqual(event, {
    line, kind: "move", side: "p2", slot: 1, key: "p2:r2", moveName: "Rock Slide", moveId: "rockslide",
    targets: [{ key: "p1:r3", side: "p1", slot: 0 }, { key: "p1:r1", side: "p1", slot: 1 }],
    spread: true, miss: true, still: true, from: { kind: "move", id: "sleeptalk", name: "Sleep Talk" },
  });
  assert.deepEqual(applyLine(state, "|move|p2b: r2|Rock Slide|p1a: r3|[spread] ")[0].targets, []);
  assert.deepEqual(applyLine(state, "|-miss|p2b: r2|p1a: r3")[0].target, event.targets[0]);
  assert.deepEqual(state.sides.p2.mons["p2:r2"].revealed.moveIds, ["rockslide"]);
});

test("HP, status, item loss and source ownership follow the player channel", () => {
  const state = battle();
  const target = state.sides.p2.mons["p2:r0"];
  const foe = state.sides.p1.mons["p1:r3"];
  const [hit] = applyLine(state, "|-damage|p2a: r0|150/191|[from] ability: Rough Skin|[of] p1a: r3");
  assert.deepEqual([hit.hp, hit.maxHp, hit.delta, hit.from, hit.of], [
    150, 191, -21, { kind: "ability", id: "roughskin", name: "Rough Skin" }, { key: foe.key, side: "p1", slot: 0 },
  ]);
  assert.equal(foe.revealed.abilityId, "roughskin");
  assert.equal(target.revealed.abilityId, null);
  assert.equal(target.hpIsPercent, false);
  assert.equal(foe.hpIsPercent, true);
  const [burn] = applyLine(state, "|-status|p2a: r0|brn|[from] move: Will-O-Wisp");
  assert.equal(burn.status, target.status);
  assert.equal(applyLine(state, "|-damage|p2a: r0|140/191 brn|[from] brn")[0].from.kind, "status");
  assert.equal(applyLine(state, "|-curestatus|p2a: r0|brn")[0].status, "brn");
  assert.equal(target.status, "");
  const [berry] = applyLine(state, "|-enditem|p2a: r0|Sitrus Berry|[eat]");
  const [heal] = applyLine(state, "|-heal|p2a: r0|180/191|[from] item: Sitrus Berry");
  assert.equal(berry.eaten, true);
  assert.deepEqual([heal.delta, heal.from.kind, target.revealed.itemGone], [40, "item", true]);
  applyLine(state, "|-item|p2a: r0|Sitrus Berry|[from] move: Recycle");
  assert.equal(target.revealed.itemGone, false);
  const set = applyLine(state, "|-sethp|p1a: r3|48/100|p2a: r0|94/191|[from] move: Pain Split");
  assert.deepEqual(set.map(e => [e.kind, e.key, e.hp]), [["sethp", foe.key, 48], ["sethp", target.key, 94]]);
  assert.equal(target.hp, 94);
  assert.equal(foe.hp, 48);
});

test("field, side, volatile and boost updates have distinct lifetimes", () => {
  const state = battle();
  const mon = state.sides.p1.mons["p1:r3"];
  applyLines(state, [
    "|-weather|RainDance|[from] ability: Drizzle|[of] p1a: r3",
    "|-fieldstart|move: Trick Room", "|-fieldstart|move: Misty Terrain",
    "|-sidestart|p1: p1|move: Tailwind", "|-start|p1a: r3|move: Substitute",
    "|-singleturn|p1a: r3|Protect", "|-setboost|p1a: r3|atk|5", "|-boost|p1a: r3|atk|2",
  ]);
  assert.deepEqual(state.field, {
    weather: { id: "raindance", name: "RainDance" }, terrain: { id: "mistyterrain", name: "Misty Terrain" },
    pseudo: { trickroom: { name: "Trick Room" } },
  });
  assert.deepEqual(state.sides.p1.conditions, { tailwind: { name: "Tailwind" } });
  assert.equal(mon.boosts.atk, 6);
  assert.equal(applyLine(state, "|-unboost|p1a: r3|atk|2")[0].amount, -2);
  assert.equal(mon.boosts.atk, 4);
  assert.equal(applyLine(state, "|-weather|RainDance|[upkeep]")[0].upkeep, true);
  assert.deepEqual(mon.volatiles, { protect: true, substitute: true });
  applyLine(state, "|turn|2");
  assert.deepEqual(mon.volatiles, { substitute: true });
  applyLines(state, [
    "|-clearboost|p1a: r3", "|-end|p1a: r3|move: Substitute", "|-sideend|p1: p1|move: Tailwind",
    "|-fieldend|move: Trick Room", "|-fieldend|move: Misty Terrain", "|-weather|none",
  ]);
  assert.equal(mon.boosts.atk, 0);
  assert.deepEqual(mon.volatiles, {});
  assert.deepEqual(state.field, { weather: null, terrain: null, pseudo: {} });
  assert.deepEqual(state.sides.p1.conditions, {});
});

test("guard activations identify the protected slot", () => {
  const state = battle();
  for (const guard of ["Protect", "Detect", "Wide Guard", "Quick Guard", "Spiky Shield", "King's Shield",
    "Baneful Bunker", "Silk Trap", "Burning Bulwark", "Max Guard"]) {
    const line = "|-activate|p2b: r2|move: " + guard;
    const [activation, protection] = applyLine(state, line);
    assert.equal(activation.name, guard);
    assert.equal(activation.kind, "activate");
    assert.equal(protection.kind, "protect");
    assert.equal(protection.line, line);
    assert.deepEqual(protection.target, { key: "p2:r2", side: "p2", slot: 1 });
  }
});

test("transform, swap, faint and drag preserve slot and roster identity", () => {
  const state = battle();
  const mon = state.sides.p2.mons["p2:r0"];
  const [transformation, swap, faint] = applyLines(state, [
    "|-transform|p2a: r0|p1a: r3", "|swap|p2a: r0|1", "|faint|p2b: r0",
  ]);
  assert.equal(transformation.targetKey, "p1:r3");
  assert.equal(mon.speciesId, "pikachu");
  assert.equal(swap.toSlot, 1);
  assert.equal(faint.key, mon.key);
  assert.deepEqual(state.sides.p2.active, ["p2:r2", mon.key]);
  const [drag] = applyLine(state, "|drag|p2b: r4|Bidoof|160/160");
  assert.equal(drag.cause, "drag");
  assert.deepEqual([mon.speciesId, mon.slot, mon.hp, mon.fainted], ["ditto", null, 0, true]);
  assert.deepEqual(state.sides.p2.active, ["p2:r2", "p2:r4"]);
});

test("an Illusion reveal can omit HP and keeps the disguised battler's observations", () => {
  const state = battle();
  const disguised = state.sides.p1.mons["p1:r3"];
  applyLines(state, ["|-boost|p1a: r3|spa|2", "|move|p1a: r3|Night Daze|p2b: r2", "|-damage|p1a: r3|67/100"]);
  const [reveal] = applyLine(state, "|replace|p1a: r4|Zoroark, L50");
  const real = state.sides.p1.mons["p1:r4"];
  assert.deepEqual([reveal.cause, reveal.hp, real.hp, real.boosts.spa], ["replace", 67, 67, 2]);
  assert.deepEqual(real.revealed.moveIds, ["nightdaze"]);
  assert.equal(disguised.slot, null);
  assert.equal(disguised.hp, null);
  assert.deepEqual(disguised.revealed.moveIds, []);
});

test("secondary messages expose their contract fields and keep raw lines", () => {
  const state = battle();
  for (const [line, kind, fields] of [
    ["|-formechange|p1a: r3|Raichu-Alola", "formechange", { speciesId: "raichualola" }],
    ["|-ability|p1a: r3|Surge Surfer", "ability", { abilityId: "surgesurfer", from: null }],
    ["|-hitcount|p1a: r3|3", "hitcount", { count: 3 }],
    ["|-block|p1a: r3|ability: Armor Tail", "block", { id: "armortail" }],
    ["|cant|p1a: r3|slp|Thunderbolt", "cant", { reason: "slp", moveId: "thunderbolt" }],
    ["|-prepare|p1a: r3|Solar Beam", "prepare", { moveId: "solarbeam" }],
    ["|-immune|p1a: r3|[from] Sandstorm", "immune", { from: { id: "sandstorm", kind: "weather", name: "Sandstorm" } }],
    ["|-notarget|p1a: r3", "notarget", {}], ["|-fail|p1a: r3|move: Protect", "fail", { reason: "move: Protect" }],
    ["|-message|one|two", "message", { text: "one|two" }], ["|new-event|something", "unknown", {}],
    ["|tie", "tie", {}],
  ]) {
    const [e] = applyLine(state, line);
    assert.equal(e.kind, kind);
    assert.equal(e.line, line);
    for (const [key, value] of Object.entries(fields)) assert.deepEqual(e[key], value);
  }
  assert.equal(state.winner, "tie");
  assert.equal(state.ended, true);
  assert.deepEqual(applyLines(state, ["", "|", ..."t: uhtml uhtmlchange showteam poke teampreview player gametype gen tier rule clearpoke teamsize start j l c inactive inactiveoff request debug".split(" ")
    .map(c => "|" + c + "|payload")]), []);
});
