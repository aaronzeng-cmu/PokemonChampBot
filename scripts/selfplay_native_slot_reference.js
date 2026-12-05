"use strict";

// Emit only each player's Showdown channel and request to the policy probe.
const fs = require("fs");
const path = require("path");
const {ReferenceBattle, loadEngine} = require("./selfplay_reference_env");
const {command} = require("./selfplay_actions");

const root = path.resolve(process.argv[2]);
const Sim = loadEngine(root);
const {extractChannelMessages} = require(path.join(root, "dist/sim/battle"));

function trace(config) {
  const game = new ReferenceBattle(Sim, config);
  const ownTeams = game.rosters.map(roster => Sim.Teams.pack(roster.map(mon => mon.set)));
  let cursor = 0;
  let held = [null, null];
  const boundaries = [];
  while (!game.battle.ended) {
    if (boundaries.length >= 160) throw Error("Reference fixture did not finish");
    const visible = extractChannelMessages(game.battle.log.slice(cursor).join("\n"), [1, 2]);
    cursor = game.battle.log.length;
    const views = game.views();
    const legal = views.map(({request}, i) => {
      if (!request.requires_action) return [];
      const choices = request.phase === "preview" ? request.preview_orders.map(order => ({order}))
        : request.legal_pairs.map(codes => ({codes}));
      return choices.map(choice => ({decision_id: request.decision_id, ...choice}));
    });
    const menus = legal.map((list, i) => list.map(choice => command(game, i, views[i].request, choice)));
    const decisions = legal.map((options, side) => {
      if (held[side]) return held[side];
      if (!options.length) return null;
      const attacks = menus[side].map((s, i) => s.includes("move ") && !s.includes("switch ") ? i : -1)
        .filter(i => i >= 0);
      const pool = attacks.length ? attacks : options.map((_, i) => i);
      return options[pool[(config.seed[side] + 163*boundaries.length) % pool.length]];
    });
    const packets = views.map(({observation, request}, side) => ({
      lines: visible[side+1], request: game.battle.sides[side].activeRequest,
      ownActive: observation.own.filter(mon => mon.active_slot !== null)
        .map(mon => [mon.active_slot, Number(mon.roster_id.slice(1)), mon.hp.hp]),
      phase: request.phase, commands: menus[side],
      selected: decisions[side] ? command(game, side, request, decisions[side]) : null,
      held: Boolean(held[side]),
    }));
    const result = game.step(decisions);
    held = result.accepted ? [null, null] : decisions.map((choice, side) => side === result.rejection.side ? null : choice);
    boundaries.push({packets, accepted: result.accepted, rejection: result.rejection ?? null, rewards: result.rewards});
    if (game.battle.log.length < cursor) throw Error("Reference channel journal regressed");
  }
  return {mode: config.information_mode, ownTeams, boundaries, winner: game.battle.winner};
}

const cases = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(cases.map(trace)));
