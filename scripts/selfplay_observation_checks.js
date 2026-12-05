"use strict";
// Review regressions: unmodified legal battle sequences and explicitly marked
// protocol/volatile fixtures are recorded separately in the release evidence.
const assert = require("assert/strict");
const fs = require("fs");
const {ReferenceBattle, loadEngine} = require("./selfplay_reference_env");
const {copy} = require("./selfplay_actions");
const K = require("./selfplay_knowledge");
function runSuite(Sim, config, helpers, only = null) {
  const {first, select, move, normalized} = helpers, passed = [], fixtures = [];
  const fresh = (teams = config.teams, mode = "cts") => new ReferenceBattle(Sim, {...config, teams, information_mode: mode});
  const preview = e => e.step(e.views().map(first));
  const mon = (e, observer, relative = "foe", slot = 0) => {
    const k = e.view(observer).observation.public; return k.creatures[k.active[relative][slot]];
  };
  const record = (name, e, setup, extra = {}) => fixtures.push({name, setup, snapshot: e.snapshot(), views: e.views(), ...extra});
  const stableRestore = e => { const s = e.snapshot(), views = e.views(); e.restore(s); assert.deepEqual(e.views(), views); assert.equal(normalized(e.snapshot()), normalized(s)); };
  const check = (name, fn) => {
    if (only && only !== name) return;
    try { fn(); passed.push(name); } catch (error) { error.message = `${name}: ${error.message}`; throw error; }
  };
  check("real-tailwind-both-player-orientations", () => {
    for (const actor of [0, 1]) {
      const witness = config.observation_cases.tailwind, teams = [witness.sets, config.teams[0]];
      if (actor) teams.reverse();
      const e = fresh(teams); preview(e);
      const before = e.knowledge.map(k => ({aliases: copy(k.aliases), count: Object.keys(k.creatures).length}));
      const result = e.step(e.views().map((v, i) => move(v, [i === actor ? "tailwind" : "protect", "protect"])));
      assert(result.accepted);
      e.knowledge.forEach((k, i) => {
        assert.equal(Object.keys(k.creatures).length, before[i].count); assert.deepEqual(k.aliases, before[i].aliases);
        const relative = i === actor ? "ally" : "foe";
        assert(k.side_conditions[relative].tailwind);
        assert.equal(k.events.find(x => x.type === "-sidestart" && x.fields[1] === "move: Tailwind").fields[0], relative);
      });
      stableRestore(e); record(`real-tailwind-player-${actor}`, e, "unmodified legal preview and real Tailwind", {witness});
    }
  });
  check("training-side-condition-inventory-and-bench-references", () => {
    const e = fresh(); preview(e);
    const inventory = [...new Set(config.training_move_inventory.map(m => e.battle.dex.moves.get(m).sideCondition).filter(Boolean))].sort();
    assert(inventory.includes("tailwind") && inventory.includes("reflect") && inventory.includes("stealthrock"));
    const aliases = e.knowledge.map(k => copy(k.aliases)), counts = e.knowledge.map(k => Object.keys(k.creatures).length);
    // Protocol boundary fixtures cover every directly declared training move
    // side condition, including screens/hazards, start/end and side annotations.
    for (const side of ["p1", "p2"]) for (const condition of inventory) {
      const name = e.battle.dex.conditions.get(condition).name;
      e.battle.add("-sidestart", `${side}: ${side}`, `move: ${name}`, `[of] ${side}: ${side}`); K.update(e);
      e.knowledge.forEach((k, i) => {
        const relative = side === `p${i + 1}` ? "ally" : "foe";
        assert(k.side_conditions[relative][K.id(name)]);
        assert.deepEqual(k.events.at(-1).fields, [relative, `move: ${name}`, `[of] ${relative}`]);
      });
      e.battle.add("-sideend", `${side}: ${side}`, `move: ${name}`); K.update(e);
      e.knowledge.forEach((k, i) => {
        assert.equal(Object.keys(k.creatures).length, counts[i]); assert.deepEqual(k.aliases, aliases[i]);
        assert.deepEqual(k.side_conditions, {ally: {}, foe: {}});
      });
    }
    const bench = e.battle.sides[0].pokemon[2];
    // The engine disallows newly inflicting a bench status. Seed an existing
    // status as fixture setup, then use its real slotless cure event.
    bench.status = "par"; assert(bench.cureStatus()); K.update(e);
    assert.equal(e.knowledge[0].creatures[`ally:${bench.name}`].status, "");
    assert.equal(Object.keys(e.knowledge[1].creatures).length, counts[1] + 1);
    // A previously unseen, legitimate bench [of] Pokemon must still resolve.
    const other = e.battle.sides[1].pokemon[2];
    e.battle.add("-heal", e.battle.sides[0].active[0], "100/100", "[from] ability: Healer", `[of] p2: ${other.name}`); K.update(e);
    assert.equal(e.knowledge[0].creatures["foe:seen2"].ability.value, "healer");
    assert.equal(e.knowledge[1].creatures[`ally:${other.name}`].ability.value, "healer");
    stableRestore(e); record("side-condition-inventory-and-bench", e, "public protocol fixtures plus engine bench status/cure; not a legal full game", {side_condition_inventory: inventory});
  });
  check("real-baton-pass-and-public-volatile-transfer", () => {
    for (const augmented of [false, true]) for (const actor of [0, 1]) {
      const witness = config.observation_cases.baton_pass, teams = [witness.sets, config.teams[0]];
      if (actor) teams.reverse();
      const e = fresh(teams); preview(e);
      e.step(e.views().map((v, i) => move(v, [i === actor ? "curse" : "protect", "protect"])));
      const expected = copy(mon(e, 1 - actor).boosts);
      assert.equal(expected.atk, 1); assert.equal(expected.def, 1); assert.equal(expected.spe, -1);
      if (augmented) {
        const source = e.battle.sides[actor].active[0];
        assert(source.addVolatile("focusenergy")); assert(source.addVolatile("torment")); K.update(e);
        assert(source.setType(["Ghost"])); e.battle.add("-start", source, "typechange", "Ghost"); K.update(e);
        assert(mon(e, 1 - actor).volatiles.focusenergy); assert(mon(e, 1 - actor).volatiles.torment);
      }
      e.step(e.views().map((v, i) => move(v, [i === actor ? "batonpass" : "protect", "protect"])));
      assert.equal(e.view(actor).request.phase, "pivot"); stableRestore(e);
      const pivot = e.snapshot(); e.step(e.views().map(first));
      const after = e.snapshot(), recipient = e.battle.sides[actor].active[0], seen = mon(e, 1 - actor);
      assert.equal(seen.species, recipient.species.name);
      for (const [stat, value] of Object.entries(expected)) { assert.equal(seen.boosts[stat], value); assert.equal(recipient.boosts[stat], value); }
      if (augmented) {
        assert(recipient.volatiles.focusenergy && seen.volatiles.focusenergy);
        assert(!recipient.volatiles.torment && !seen.volatiles.torment);
        assert(!seen.volatiles.typechange); assert.deepEqual(seen.types, recipient.getTypes());
      }
      stableRestore(e); e.restore(pivot); e.step(e.views().map(first)); assert.equal(normalized(e.snapshot()), normalized(after));
      record(`baton-pass-player-${actor}-augmented-${augmented}`, e, augmented ? "real Curse/pass with explicit engine Focus Energy/Torment fixture setup" : "unmodified legal Curse/pass/pivot", {witness});
      // The same stages/volatiles must not survive an ordinary switch.
      e.step(e.views().map((v, i) => i === actor ? select(v, as => as[0].kind === "switch" && as[1].kind === "move") : move(v, ["protect", "protect"])));
      assert.deepEqual(mon(e, 1 - actor).boosts, {}); assert.deepEqual(mon(e, 1 - actor).volatiles, {});
    }
  });
  for (const augmented of [false, true]) check(augmented ? "illusion-public-status-boosts-volatiles-and-later-damage" : "real-illusion-damaging-reveal", () => {
    const witness = config.observation_cases.illusion, e = fresh([witness.sets, config.teams[0]]); preview(e);
    const source = e.battle.sides[0].active[0], oldKey = e.knowledge[1].active.foe[0]; assert(source.illusion);
    if (augmented) { assert(source.setStatus("par")); e.battle.boost({def: 1}, source); assert(source.addVolatile("focusenergy")); K.update(e); }
    const choices = () => [move(e.view(0), ["faketears", "protect"], [2, 1]), move(e.view(1), ["protect", "icywind"])];
    const root = e.snapshot(); e.step(choices());
    assert.equal(source.illusion, null); assert(source.hp > 0 && source.hp < source.maxhp);
    const newKey = e.knowledge[1].active.foe[0], seen = mon(e, 1), old = e.knowledge[1].creatures[oldKey];
    assert.notEqual(newKey, oldKey); assert.equal(seen.species, "Zoroark-Hisui");
    assert(seen.hp); assert.equal(seen.hp.exact, null);
    const fraction = source.hp / source.maxhp, [lo, hi] = seen.hp.fraction_interval;
    assert(fraction >= lo && fraction <= hi); assert.deepEqual(seen.hp, old.hp);
    assert.equal(old.reconciled_to, newKey); assert.equal(old.brought_evidence, "reconciled-appearance");
    assert.equal(seen.appearance_history.at(-1).from, oldKey);
    if (augmented) { assert.equal(seen.status, "par"); assert.equal(seen.boosts.def, 1); assert(seen.volatiles.focusenergy); }
    const after = e.snapshot(); stableRestore(e); e.restore(root); e.step(choices()); assert.equal(normalized(e.snapshot()), normalized(after));
    const frozenAppearanceHp = copy(e.knowledge[1].creatures[oldKey].hp), beforeHp = copy(mon(e, 1).hp);
    for (let attempt = 0; attempt < 4 && normalized(mon(e, 1).hp) === normalized(beforeHp); attempt++) e.step(choices());
    assert.notDeepEqual(mon(e, 1).hp, beforeHp); assert.deepEqual(e.knowledge[1].creatures[oldKey].hp, frozenAppearanceHp);
    assert.equal(e.knowledge[1].active.foe[0], newKey); stableRestore(e);
    record(`illusion-augmented-${augmented}`, e, augmented ? "real damaging reveal with explicit engine paralysis/boost/volatile fixture setup" : "unmodified legal Illusion and Icy Wind", {witness});
  });
  check("ots-published-fields-and-separate-reset-privacy", () => {
    const e = fresh(config.teams, "ots");
    for (const side of [0, 1]) {
      const prefix = `|showteam|p${2 - side}|`, actual = Sim.Teams.unpack(e.battle.log.find(x => x.startsWith(prefix)).slice(prefix.length));
      const expected = actual.map(s => ({species: s.species, item: s.item, ability: s.ability, moves: [...s.moves].sort(), nature: s.nature, gender: s.gender || "", level: s.level}));
      const sheet = e.view(side).observation.open_team_sheet;
      assert.deepEqual(sheet, expected.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b))));
      assert(sheet.every(s => Object.keys(s).sort().join() === "ability,gender,item,level,moves,nature,species"));
      assert(sheet.every(s => s.nature && s.level));
    }
    const changed = copy(config.teams), s = changed[1][0]; s.nature = s.nature === "Serious" ? "Hardy" : "Serious";
    assert.notDeepEqual(fresh(changed, "ots").view(0), e.view(0));
    assert.deepEqual(fresh(changed, "cts").view(0), fresh(config.teams, "cts").view(0));
    const hidden = copy(config.teams), points = hidden[1][0].points || hidden[1][0].evs, stat = Object.keys(points).find(k => points[k] > 0);
    assert(stat); points[stat]--;
    assert.deepEqual(fresh(hidden, "ots").view(0), e.view(0));
    const before = e.view(0); e.battle.sides[1].pokemon[0].set.nature = "Serious"; assert.deepEqual(e.view(0), before);
    stableRestore(e); record("published-ots-and-reset-privacy", e, "public engine OTS; independent legal resets vary nature or hidden points");
  });
  check("illusion-appearance-evidence-reattribution", () => {
    const result = require("./selfplay_identity_checks").runSuite(Sim, config, helpers);
    fixtures.push(...result.fixtures);
  });
  if (only && !passed.length) throw Error(`Unknown observation case: ${only}`);
  return {schema_version: 1, passed, count: passed.length, fixtures};
}
module.exports = {runSuite};
if (require.main === module) {
  const config = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
  const report = runSuite(loadEngine(process.argv[2]), config, require("./selfplay_reference_checks"), process.argv[5]);
  if (process.argv[4]) fs.writeFileSync(process.argv[4], JSON.stringify(report, null, 2) + "\n");
  process.stdout.write(JSON.stringify({passed: report.passed, count: report.count, fixture_count: report.fixtures.length}) + "\n");
}
