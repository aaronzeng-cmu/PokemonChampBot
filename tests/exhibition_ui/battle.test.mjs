import test from "node:test";
import assert from "node:assert/strict";
import { createBattleState, applyLines } from "../../web/exhibition/js/protocol.js";
import { createComposer } from "../../web/exhibition/js/composer.js";
import { effectiveness } from "../../web/exhibition/js/typechart.js";
import ots_mega from "./fixtures/ots_mega.json" with { type: "json" };
import commander from "./fixtures/commander.json" with { type: "json" };
import pivot from "./fixtures/pivot.json" with { type: "json" };
import cts from "./fixtures/cts.json" with { type: "json" };
import double_ko from "./fixtures/double_ko.json" with { type: "json" };

const fixtures = { ots_mega, commander, pivot, cts, double_ko };
const speciesId = details => details.split(",")[0].toLowerCase().replace(/[^a-z0-9]/g, "");
const keyOf = ident => ident.replace(": ", ":");
const newState = (step, myTeam = step.human_team) => createBattleState({
  myTeam, opponentSheet: step.opponent_sheet, sheetMode: step.sheet_mode,
});

function offeredCodes(options) {
  const codes = options.pass === null ? [] : [options.pass];
  codes.push(...options.switches.map(s => s.code));
  for (const move of options.moves) {
    for (const choices of Object.values(move.mechanics)) codes.push(...choices.map(c => c.code));
  }
  return codes.sort((a, b) => a - b);
}

for (const [name, { steps }] of Object.entries(fixtures)) {
  test(name + " player-channel state agrees with every decision and terminal result", () => {
    const state = newState(steps[0]);
    const foe = [null, null];
    const seen = new Set();
    const maxHp = new Map();
    let offset = 0;
    for (const step of steps) {
      assert.equal(step.log_offset, offset);
      offset += step.public_log.length;
      assert.equal(step.log_total, offset);
      for (const line of step.public_log) {
        const ownSwitch = /^\|(?:switch|drag|replace)\|p1[ab]: (r\d)\|/.exec(line);
        if (ownSwitch) seen.add("p1:" + ownSwitch[1]);
        const opponent = /^\|(?:switch|drag|replace|detailschange|-formechange)\|p2([ab]): (r\d)\|([^|]+)/.exec(line);
        if (opponent) foe[opponent[1] === "a" ? 0 : 1] = ["p2:" + opponent[2], speciesId(opponent[3])];
      }
      const events = applyLines(state, step.public_log);
      for (const e of events.filter(e => e.kind === "unknown")) {
        // A White Herb can issue this command outside the work order's event vocabulary.
        assert.equal(e.line.split("|")[1], "-clearnegativeboost");
      }
      assert.equal(state.turn, step.turn);
      assert.equal(state.ended, step.status === "terminal");
      for (const [slot, expected] of foe.entries()) {
        const key = state.sides.p2.active[slot];
        if (!expected) { assert.equal(key, null); continue; }
        assert.deepEqual([key, state.sides.p2.mons[key].speciesId], expected);
        assert.equal(state.sides.p2.mons[key].hpIsPercent, true);
      }
      for (const [i, p] of (step.ui.active_request?.side.pokemon ?? []).entries()) {
        const key = keyOf(p.ident);
        const m = state.sides.p1.mons[key];
        const [hp, max] = p.condition.split(" ")[0].split("/").map(Number);
        if (max) maxHp.set(key, max);
        assert.equal(m.speciesId, speciesId(p.details), key);
        assert.equal(m.fainted, p.condition.endsWith(" fnt"), key);
        assert.equal(m.slot, p.active ? i : null, key);
        assert.equal(m.hpIsPercent, false);
        if (p.active) assert.equal(state.sides.p1.active[i], key);
        // A never-sent reserve's EV-dependent HP exists only in this private request.
        assert.equal(m.hp, seen.has(key) ? hp : null, key);
        assert.equal(m.maxHp, seen.has(key) ? maxHp.get(key) : null, key);
      }
    }
    const end = steps.at(-1);
    assert.equal(end.status, "terminal");
    assert.equal(state.winner, { human: "p1", bot: "p2", tie: "tie" }[end.winner]);
  });

  test(name + " also tracks exact reserve HP when initialized with first-request conditions", () => {
    const request = steps.find(s => s.ui.active_request).ui.active_request;
    const initial = new Map(request.side.pokemon.map(p => [keyOf(p.ident), p.condition]));
    const state = newState(steps[0], steps[0].human_team.map(m => ({
      ...m, condition: initial.get("p1:" + m.roster_id),
    })));
    for (const step of steps) {
      applyLines(state, step.public_log);
      for (const p of step.ui.active_request?.side.pokemon ?? []) {
        const key = keyOf(p.ident);
        const m = state.sides.p1.mons[key];
        const [hp, max] = p.condition.split(" ")[0].split("/");
        assert.equal(m.hp, Number(hp));
        assert.equal(m.maxHp, Number(max ?? initial.get(key).split("/")[1]));
      }
    }
  });

  test(name + " reaches every command and offers exactly the legal partner actions", () => {
    for (const { ui } of steps.filter(s => ["move", "pivot", "replacement"].includes(s.phase))) {
      const composer = createComposer(ui);
      assert.equal(composer.commandIndex(), null);
      for (const [k, [a, b]] of ui.legal_pairs.entries()) {
        composer.clear(1);
        composer.select(0, a);
        composer.select(1, b);
        assert.deepEqual(composer.selection, [a, b]);
        assert.ok(composer.isComplete());
        assert.equal(composer.commandIndex(), k);
        assert.deepEqual(ui.joint_options[k].codes, [a, b]);
      }
      for (const slot of [0, 1]) {
        const other = 1 - slot;
        composer.clear(other);
        for (const code of new Set(ui.legal_pairs.map(pair => pair[slot]))) {
          composer.select(slot, code);
          const expected = ui.legal_pairs.filter(p => p[slot] === code).map(p => p[other]).sort((a, b) => a - b);
          assert.deepEqual(offeredCodes(composer.options(other)), expected);
          for (const a of ui.slots[other]) {
            assert.deepEqual(composer.action(a.code, other), a);
            if (!expected.includes(a.code)) {
              assert.throws(() => composer.select(other, a.code), RangeError);
              assert.equal(composer.selection[other], null);
            }
          }
        }
      }
    }
  });
}

test("Mega, Commander, pivot, CTS and a same-turn double KO all occurred", () => {
  const state = newState(ots_mega.steps[0]);
  let evolved = false;
  for (const step of ots_mega.steps) {
    for (const e of applyLines(state, step.public_log)) {
      if (e.kind !== "mega" || e.side !== "p1") continue;
      const mon = state.sides.p1.mons[e.key];
      const sheet = step.human_team.find(m => m.roster_id === mon.rosterId);
      assert.equal(e.speciesId, sheet.mega.species_id);
      assert.equal(mon.speciesId, e.speciesId);
      assert.ok(mon.megaEvolved);
      evolved = true;
    }
  }
  assert.ok(evolved);
  const lead = commander.steps[1];
  const pair = lead.ui.active_request.side.pokemon.slice(0, 2);
  assert.equal(speciesId(pair[0].details), "dondozo");
  assert.match(pair[1].details, /^Tatsugiri/);
  assert.ok(pair[1].commanding);
  const orders = createComposer(lead.ui);
  assert.equal(orders.options(1).onlyPass, true);
  orders.autoFill();
  assert.deepEqual(orders.selection, [null, orders.options(1).pass]);
  assert.ok(pivot.steps.some(s => s.phase === "pivot"));
  assert.equal(cts.steps[0].sheet_mode, "cts");
  for (const m of Object.values(newState(cts.steps[0]).sides.p2.mons)) {
    assert.deepEqual(m.revealed, { itemId: null, itemGone: false, abilityId: null, moveIds: [] });
  }
  const turns = double_ko.steps.flatMap(s => s.public_log).join("\n").split(/^\|turn\|\d+$/m);
  assert.ok(turns.some(turn => ["p1", "p2"].some(side => ["a", "b"].every(slot =>
    turn.includes("|faint|" + side + slot + ":")))));
});

test("type effectiveness uses the English dex and only known immunities", () => {
  const { dex } = ots_mega;
  assert.equal(effectiveness("Dark", ["Psychic", "Dragon"], dex), 2);
  assert.equal(effectiveness("Ice", ["Dragon", "Flying"], dex), 4);
  assert.equal(effectiveness("Electric", ["Ground"], dex), 0);
  for (const known of [false, true]) {
    assert.equal(effectiveness("Ground", ["Dragon", "Psychic"], dex, { abilityId: "levitate", abilityKnown: known }),
      known ? 0 : 1);
  }
  assert.equal(effectiveness("Grass", ["Rock", "Dark"], dex), 2);
  assert.equal(effectiveness("Grass", ["Fire", "Flying"], dex), 0.25);
  for (const type of [null, undefined]) assert.equal(effectiveness(type, ["Ground"], dex), null);
});
