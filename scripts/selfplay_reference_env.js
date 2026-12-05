"use strict";
// Offline reference oracle. FullBattleState/snapshot is a trusted control-plane
// object; only view(side) crosses the actor boundary.
const path = require("path");
const A = require("./selfplay_actions");
const K = require("./selfplay_knowledge");
const {copy} = A;
function publishedSheets(Sim, battle) {
  const start = battle.log.length;
  battle.showOpenTeamSheets();
  return ["p1", "p2"].map(side => {
    const prefix = `|showteam|${side}|`, line = battle.log.slice(start).find(line => line.startsWith(prefix));
    if (!line) throw Error("Reference did not publish an open team sheet");
    // Unpacking may synthesize defaults. Whitelist only publicly published
    // fields; never copy allocations, names or private roster identities.
    return Sim.Teams.unpack(line.slice(prefix.length)).map(s => {
      const row = {species: s.species, item: s.item, ability: s.ability, moves: [...s.moves].sort(),
        nature: s.nature, gender: s.gender || "", level: s.level};
      for (const key of ["gigantamax", "teraType", "hpType"]) if (s[key]) row[key] = s[key];
      return row;
    }).sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));
  });
}
class ReferenceBattle {
  constructor(Sim, config) {
    this.Sim = Sim;
    if (!["cts", "ots", "perfect_information_diagnostic"].includes(config.information_mode || "cts")) throw Error("Unknown information mode");
    this.mode = config.information_mode || "cts";
    const format = Sim.Dex.formats.get(config.format_id);
    if (!format.exists || format.gameType !== "doubles" || !format.mod.startsWith("champions")) throw Error("Unavailable Champions doubles format");
    this.format = config.format_id;
    const teams = config.teams.map(team => {
      const sets = typeof team === "string" ? Sim.Teams.import(team) : copy(team).map(s => ({
        name: s.name, species: s.species, item: s.item, ability: s.ability, nature: s.nature,
        gender: s.gender, level: s.level, evs: s.points || s.evs, ivs: s.ivs, moves: s.moves, teraType: s.tera_type || s.teraType,
      }));
      if (!sets || sets.length !== 6) throw Error("Six-member team required");
      sets.forEach((s, i) => { s.name = `r${i}`; });
      const errors = new Sim.TeamValidator(config.format_id).validateTeam(sets) || [];
      if (errors.length) throw Error(`Illegal reference team: ${errors.join("; ")}`);
      return sets;
    });
    if (teams.length !== 2 || !Array.isArray(config.seed) || config.seed.length !== 4) throw Error("Two teams and explicit four-word simulator seed required");
    this.battle = new Sim.Battle({formatid: config.format_id, seed: config.seed,
      p1: {name: "p1", team: Sim.Teams.pack(teams[0])}, p2: {name: "p2", team: Sim.Teams.pack(teams[1])}});
    this.sheets = this.mode === "ots" ? publishedSheets(Sim, this.battle) : [null, null];
    this.rosters = this.battle.sides.map(side => side.pokemon.map((p, i) => ({id: `r${i}`, set: copy(p.set),
      initial_hp: p.maxhp, initial_stats: copy(p.baseStoredStats),
      initial_moves: p.moveSlots.map(m => ({id: m.id, pp: m.pp, max_pp: m.maxpp}))})));
    this.knowledge = [K.initial(), K.initial()]; this.cursor = 0; this.revisions = [0, 0]; this.previewDone = false;
    this.counts = {boundaries: 0, actor_decisions: 0, preview_decisions: 0, interruption_decisions: 0, completed_turns: 0, rejections: 0};
    this.rewardDelivered = false;
    K.update(this);
  }
  idFor(side, p) { return p?.set.name; }
  view(side) {
    if (![0, 1].includes(side)) throw Error("Actor side must be 0 or 1");
    return {observation: K.observation(this, side), request: A.request(this, side)};
  }
  views() { return [this.view(0), this.view(1)]; }
  snapshot() {
    return copy({schema: "full-battle-state-v1", format_id: this.format, mode: this.mode,
      battle: this.battle.toJSON(), requests: this.battle.sides.map(s => s.activeRequest),
      rosters: this.rosters, sheets: this.sheets, knowledge: this.knowledge, cursor: this.cursor,
      revisions: this.revisions, previewDone: this.previewDone, counts: this.counts, rewardDelivered: this.rewardDelivered});
  }
  restore(snapshot) {
    const s = copy(snapshot);
    if (s.schema !== "full-battle-state-v1" || s.format_id !== this.format) throw Error("Incompatible trusted snapshot");
    if (s.knowledge?.length !== 2 || s.knowledge.some(k => k.schema !== "player-knowledge-v2"))
      throw Error("Incompatible knowledge journal; replay older snapshots with their frozen oracle");
    // Native fromJSON regenerates requests and can mutate hidden locked/trapping
    // flags. Null tombstones bypass regeneration; restore exact requests after.
    s.battle.sides.forEach(side => { side.activeRequest = null; });
    const battle = this.Sim.Battle.fromJSON(s.battle);
    battle.sides.forEach((side, i) => { side.activeRequest = s.requests[i]; });
    this.battle = battle;
    for (const key of ["rosters", "sheets", "knowledge", "cursor", "revisions", "previewDone", "counts", "rewardDelivered"]) this[key] = s[key];
    this.mode = s.mode;
  }
  advance_until_decision() {
    // The simulator itself runs the queue until a real request/terminal. There
    // is no automatic actor or default continuation in this operation.
    if (!this.battle.ended && !this.battle.sides.some(s => s.activeRequest && !s.activeRequest.wait)) throw Error("No decision boundary");
    return this.views();
  }
  step(choices) {
    if (this.battle.ended) throw Error("Cannot act after terminal");
    if (!Array.isArray(choices) || choices.length !== 2) throw Error("Atomic step requires two side positions (null for waits)");
    const before = this.snapshot(), views = this.views(), commands = [null, null];
    // Validate both against actor DTOs before changing any state.
    for (let i = 0; i < 2; i++) {
      if (views[i].request.requires_action) commands[i] = A.command(this, i, views[i].request, choices[i]);
      else if (choices[i] !== null) throw Error("Waiting side must supply null");
    }
    try {
      for (let i = 0; i < 2; i++) {
        if (commands[i] === null) continue;
        const side = this.battle.sides[i];
        if (!side.choose(commands[i]) || !side.isChoiceDone()) {
          const corrected = copy(side.activeRequest), error = side.choice.error || "Reference rejected choice";
          const changed = JSON.stringify(corrected) !== JSON.stringify(before.requests[i]);
          this.restore(before);
          if (!changed) throw Error(`Contract/reference disagreement: ${error}`);
          this.battle.sides[i].activeRequest = corrected;
          this.revisions[i]++; this.counts.rejections++;
          return {accepted: false, rejection: {side: i, error}, views: this.views(), rewards: [0, 0], completed_turns: 0};
        }
      }
      if (!this.battle.allChoicesDone()) throw Error("Incomplete atomic choices");
      const turn = this.battle.turn, eventStart = this.knowledge.map(k => k.events.length);
      this.battle.commitChoices();
      this.previewDone ||= views.some(v => v.request.phase === "preview");
      this.counts.boundaries++;
      const completed = turn >= 1 && (this.battle.turn > turn || this.battle.ended) ? 1 : 0;
      this.counts.completed_turns += completed;
      views.forEach((v, i) => {
        this.revisions[i]++;
        if (!v.request.requires_action) return;
        this.counts.actor_decisions++;
        if (v.request.phase === "preview") this.counts.preview_decisions++;
        if (["pivot", "replacement"].includes(v.request.phase)) this.counts.interruption_decisions++;
      });
      K.update(this);
      const rewards = [0, 0];
      if (this.battle.ended && !this.rewardDelivered) {
        const value = !this.battle.winner ? 0 : this.battle.winner === "p1" ? 1 : -1;
        rewards[0] = value; rewards[1] = -value; this.rewardDelivered = true;
      }
      return {accepted: true, views: this.advance_until_decision(), rewards, completed_turns: completed,
        events: this.knowledge.map((k, i) => copy(k.events.slice(eventStart[i])))};
    } catch (error) { this.restore(before); throw error; }
  }
  resolve_complete_turn(choices, continuation, policy_id, cap = 32) {
    if (!policy_id || typeof continuation !== "function" || !Number.isInteger(cap) || cap < 1) throw Error("Explicit bounded continuation policy and identity required");
    if (!this.views().some(v => v.request.phase === "move")) throw Error("Complete-turn root must be an ordinary move boundary");
    const root = this.snapshot(), turn = this.battle.turn, trace = [];
    try {
      let result = this.step(choices), n = 0;
      if (!result.accepted) return {...result, continuation: [], policy_id};
      while (!this.battle.ended && !(this.battle.turn > turn && this.battle.requestState === "move")) {
        if (++n > cap) throw Error("Continuation decision cap exceeded");
        const next = result.views.map((v, i) => v.request.requires_action ? continuation(copy(v), i) : null);
        const entry = {policy_id, choices: copy(next), phases: result.views.map(v => v.request.phase)};
        result = this.step(next);
        trace.push({...entry, accepted: result.accepted, rejection: result.rejection || null});
      }
      return {...result, continuation: trace, policy_id, completed_turns: this.counts.completed_turns - root.counts.completed_turns};
    } catch (error) { this.restore(root); throw error; }
  }
}
function loadEngine(root) { return require(path.join(path.resolve(root), "dist/sim")); }
module.exports = {ReferenceBattle, loadEngine};
