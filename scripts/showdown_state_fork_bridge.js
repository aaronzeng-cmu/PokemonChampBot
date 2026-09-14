#!/usr/bin/env node
"use strict";

/*
 * Small line-delimited JSON bridge for the pinned local Showdown simulator.
 * Keeping the Battle object in one Node process is important: the Python
 * collector can restore exact serialized state without trying to reproduce
 * simulator internals in poke-env.
 */

const crypto = require("crypto");
const fs = require("fs");
const path = require("path");
const readline = require("readline");

const simulatorRoot = path.resolve(
  process.argv[2] || path.resolve(__dirname, "..", "..", "pokemon-showdown")
);
const modulePath = path.join(simulatorRoot, "dist", "sim", "index.js");
if (!fs.existsSync(modulePath)) {
  throw new Error(`Compiled Showdown simulator not found: ${modulePath}`);
}
const Sim = require(modulePath);

let battle = null;

function normalizeValue(value, key = "") {
  if (Array.isArray(value)) return value.map((entry) => normalizeValue(entry, key));
  if (value && typeof value === "object") {
    const output = {};
    for (const name of Object.keys(value).sort()) {
      output[name] = normalizeValue(value[name], name);
    }
    return output;
  }
  if (typeof value === "string" && (key === "log" || key === "messageLog" || key === "inputLog")) {
    return value.split("\n").map((line) =>
      line.startsWith("|t:|") ? "|t:|" : line
    ).join("\n");
  }
  return value;
}

function stateHash(state) {
  const normalized = normalizeValue(state);
  return crypto.createHash("sha256").update(JSON.stringify(normalized)).digest("hex");
}

function sideSummary(side) {
  if (!side) return null;
  const pokemon = side.pokemon || [];
  const totalHp = pokemon.reduce((sum, entry) => sum + Math.max(0, Number(entry && entry.hp) || 0), 0);
  const totalMaxHp = pokemon.reduce((sum, entry) => sum + Math.max(0, Number(entry && entry.maxhp) || 0), 0);
  return {
    id: side.id,
    name: side.name,
    requestState: side.requestState,
    pokemonLeft: side.pokemonLeft,
    totalHp,
    totalMaxHp,
    active: side.active.map((pokemon) => pokemon ? {
      position: pokemon.position,
      species: pokemon.species && pokemon.species.id,
      hp: pokemon.hp,
      maxhp: pokemon.maxhp,
      fainted: pokemon.fainted,
    } : null),
  };
}

function summary() {
  if (!battle) throw new Error("No battle has been created");
  return {
    requestState: battle.requestState,
    turn: battle.turn,
    ended: !!battle.ended,
    winner: battle.winner || null,
    startingPrngSeed: battle.prngSeed,
    prngSeed: battle.prng.getSeed(),
    sides: battle.sides.map(sideSummary),
  };
}

function currentRequests() {
  if (!battle) throw new Error("No battle has been created");
  return {
    summary: summary(),
    sides: battle.sides.map((side) => side ? {
      id: side.id,
      requestState: side.requestState,
      request: side.activeRequest,
    } : null),
  };
}

// The max-damage callback is intentionally implemented in the pinned
// simulator process.  Calling getDamage from Python (or replacing it with a
// base-power heuristic) would lose type, ability, item, weather, spread and
// generation-specific mechanics.  This adapter only chooses from the exact
// request surface; it does not advance the battle.
function maxDamageChoice(sideId) {
  if (!battle) throw new Error("No battle has been created");
  const side = battle.getSide(String(sideId));
  if (!side) throw new Error(`Unknown battle side: ${sideId}`);
  const request = side.activeRequest;
  if (!request) throw new Error(`Side ${sideId} has no active request`);

  const formatOffset = (offset) => {
    if (!offset) return "";
    return ` ${offset > 0 ? "+" : ""}${offset}`;
  };
  const legalMoveFragments = (pokemon, moveRequest) => {
    if (!pokemon || pokemon.fainted || Number(pokemon.hp) <= 0 || !moveRequest) {
      return [{text: "pass", move: null, activeMove: null, targetLoc: 0}];
    }
    const fragments = [];
    for (let index = 0; index < (moveRequest.moves || []).length; index++) {
      const move = moveRequest.moves[index];
      if (!move || move.disabled || (move.pp !== undefined && Number(move.pp) <= 0)) continue;
      const activeMove = battle.dex.getActiveMove(move.id);
      // Locked/charging requests intentionally omit ``target``.  Showdown's
      // chooser then requires the default target token (no explicit offset),
      // even when the underlying Dex move normally targets a foe.
      const requestTarget = String(move.target || "");
      const choices = requestTarget && battle.actions.targetTypeChoices(requestTarget)
        ? [1, 2, -1, -2, 0].filter((loc) =>
          battle.validTargetLoc(loc, pokemon, requestTarget)
        )
        : [0];
      for (const targetLoc of choices) {
        // A target location of zero is only valid for moves that do not ask
        // the player to select a target (or in a singles-like request).
        if (targetLoc === 0 && requestTarget && battle.actions.targetTypeChoices(requestTarget) && pokemon.side.active.length >= 2) {
          continue;
        }
        fragments.push({
          text: `move ${index + 1}${formatOffset(targetLoc)}`,
          move,
          activeMove,
          targetLoc,
        });
      }
    }
    return fragments.length ? fragments : [{text: "auto", move: null, activeMove: null, targetLoc: 0}];
  };

  const switchFragments = (slot) => {
    const force = Boolean((request.forceSwitch || [])[slot]);
    if (!force) return [{text: "pass", score: 0}];
    const available = [];
    for (let index = side.active.length; index < side.pokemon.length; index++) {
      const pokemon = side.pokemon[index];
      if (pokemon && !pokemon.fainted && pokemon.hp > 0) available.push(index + 1);
    }
    return available.length ? available.map((index) => ({text: `switch ${index}`, score: 0})) : [{text: "pass", score: 0}];
  };

  if (battle.requestState === "switch" || request.forceSwitch) {
    const slots = [switchFragments(0), switchFragments(1)];
    const pairs = [];
    for (const left of slots[0]) {
      for (const right of slots[1]) {
        if (left.text === right.text && left.text.startsWith("switch ")) continue;
        pairs.push({choice: `${left.text}, ${right.text}`, score: 0});
      }
    }
    // When both active slots faint at once but only one bench Pokémon remains,
    // Showdown accepts a replacement for one slot and a pass placeholder for
    // the other (for example ``switch 4, pass``).  The per-slot candidate
    // lists intentionally contain only legal switch IDs, so add these
    // asymmetric pairs explicitly instead of treating the duplicate-switch
    // exclusion above as an exhausted bench.
    if (!pairs.length && slots[0].some((row) => row.text.startsWith("switch ")) &&
        slots[1].some((row) => row.text.startsWith("switch "))) {
      const leftSwitch = slots[0].find((row) => row.text.startsWith("switch "));
      const rightSwitch = slots[1].find((row) => row.text.startsWith("switch "));
      if (leftSwitch && rightSwitch && leftSwitch.text === rightSwitch.text) {
        pairs.push({choice: `${leftSwitch.text}, pass`, score: 0});
        pairs.push({choice: `pass, ${rightSwitch.text}`, score: 0});
      }
    }
    // A terminal forced-switch request can briefly survive until the other
    // side submits its choice even though no replacement remains.  Showdown
    // accepts the deterministic pass placeholders for those already-fainted
    // slots; throwing here would discard an otherwise valid censored/terminal
    // rollout row.
    if (!pairs.length) {
      return {choice: "pass, pass", score: 0, candidates_considered: 0, contract: "showdown_max_damage_v1"};
    }
    return {choice: pairs[0].choice, score: 0, candidates_considered: pairs.length, contract: "showdown_max_damage_v1"};
  }

  const moveRequests = request.active || [];
  const fragments = [0, 1].map((slot) => legalMoveFragments(side.active[slot], moveRequests[slot]));
  const sourceState = JSON.parse(JSON.stringify(battle.toJSON()));

  const damageFor = (pokemon, activeMove, targetLoc) => {
    if (!pokemon || !activeMove) return 0;
    let targets = [];
    if (activeMove.target === "allAdjacentFoes") {
      targets = pokemon.adjacentFoes();
    } else if (activeMove.target === "allAdjacent") {
      targets = [...pokemon.adjacentFoes(), ...pokemon.adjacentAllies()];
    } else if (activeMove.target === "all") {
      targets = battle.getAllActive().filter((target) => target !== pokemon);
    } else if (activeMove.target === "self" || activeMove.target === "allySide" || activeMove.target === "allyTeam") {
      return 0;
    } else {
      const target = battle.getTarget(pokemon, activeMove, targetLoc);
      if (target) targets = [target];
    }
    let total = 0;
    for (const target of targets) {
      if (!target || target.fainted) continue;
      const value = battle.actions.getDamage(pokemon, target, activeMove, true);
      if (typeof value === "number" && Number.isFinite(value)) total += Math.max(0, value);
    }
    return total;
  };

  const prepareDamageMove = (pokemon, activeMove, targetLoc) => {
    if (!pokemon || !activeMove) return activeMove;
    // ``getDamage`` is normally called after Showdown's move pipeline has
    // run ModifyType/ModifyMove.  Reproduce those preparation hooks on the
    // restored candidate state so callback-dependent moves (for example Beat
    // Up, which populates ``move.allies``) see the same metadata as a real
    // move.  Without this, a callback can throw while reading an unset field
    // and abort an otherwise valid native max-damage continuation.
    const target = battle.getTarget(pokemon, activeMove, targetLoc);
    // A few item/ability ModifyMove handlers consult ``battle.activeMove``
    // while preparing the move.  The normal useMove pipeline sets this before
    // dispatching the hooks, so mirror that ordering here.
    battle.setActiveMove(activeMove, pokemon, target);
    battle.singleEvent("ModifyType", activeMove, null, pokemon, target, activeMove, activeMove);
    battle.singleEvent("ModifyMove", activeMove, null, pokemon, target, activeMove, activeMove);
    let prepared = battle.runEvent("ModifyType", pokemon, target, activeMove, activeMove);
    prepared = battle.runEvent("ModifyMove", pokemon, target, prepared, prepared);
    return prepared || activeMove;
  };

  const scoreFragment = (slot, fragment) => {
    if (!fragment.activeMove || !side.active[slot]) return 0;
    // getDamage may consume PRNG and invoke mechanics callbacks.  Score each
    // candidate from an independent restored state so ranking is deterministic
    // and cannot mutate the live battle/request.
    battle = Sim.Battle.fromJSON(JSON.parse(JSON.stringify(sourceState)));
    const freshSide = battle.getSide(String(sideId));
    const freshMoveRequest = (freshSide.activeRequest && freshSide.activeRequest.active || [])[slot];
    const freshPokemon = freshSide.active[slot];
    const freshMove = freshMoveRequest && freshMoveRequest.moves
      ? freshMoveRequest.moves.find((move) => move && move.id === fragment.move.id)
      : null;
    const activeMove = battle.dex.getActiveMove((freshMove && freshMove.id) || fragment.activeMove.id);
    const preparedMove = prepareDamageMove(freshPokemon, activeMove, fragment.targetLoc);
    return damageFor(freshPokemon, preparedMove, fragment.targetLoc);
  };

  // Score each slot's legal fragment once, then combine the two vectors.  A
  // naive pairwise implementation would restore and run the damage engine
  // twice for every joint pair, which makes continuation strata needlessly
  // expensive while producing the same additive max-damage ranking.
  const leftScores = fragments[0].map((fragment) => scoreFragment(0, fragment));
  const rightScores = fragments[1].map((fragment) => scoreFragment(1, fragment));
  const scored = [];
  for (let leftIndex = 0; leftIndex < fragments[0].length; leftIndex++) {
    for (let rightIndex = 0; rightIndex < fragments[1].length; rightIndex++) {
      scored.push({
        choice: `${fragments[0][leftIndex].text}, ${fragments[1][rightIndex].text}`,
        score: leftScores[leftIndex] + rightScores[rightIndex],
      });
    }
  }
  // Restore the exact pre-query state before returning to Python.
  battle = Sim.Battle.fromJSON(JSON.parse(JSON.stringify(sourceState)));
  scored.sort((a, b) => b.score - a.score || a.choice.localeCompare(b.choice));
  const best = scored[0];
  return {
    choice: best.choice,
    score: best.score,
    candidates_considered: scored.length,
    contract: "showdown_max_damage_v1",
  };
}

function response(id, payload) {
  process.stdout.write(JSON.stringify({id, ok: true, ...payload}) + "\n");
}

function handle(message) {
  const id = message.id;
  const op = message.op;
  switch (op) {
    case "create":
      {
        const options = {...(message.options || {})};
        // Accept either Showdown packed teams or the human-readable export
        // used by this repository.  Battle.getTeam intentionally treats a
        // non-packed string as an already-packed payload, so normalize exports
        // here instead of silently falling back to random teams.
        for (const side of ["p1", "p2", "p3", "p4"]) {
          const player = options[side];
          if (player && typeof player.team === "string" && player.team.includes("\n")) {
            options[side] = {...player, team: Sim.Teams.pack(Sim.Teams.import(player.team))};
          }
        }
        battle = new Sim.Battle(options);
      }
      response(id, {summary: summary(), state: battle.toJSON(), state_hash: stateHash(battle.toJSON())});
      return;
    case "restore":
      battle = Sim.Battle.fromJSON(message.state);
      response(id, {summary: summary(), state_hash: stateHash(battle.toJSON())});
      return;
    case "snapshot": {
      const state = battle.toJSON();
      response(id, {summary: summary(), state, state_hash: stateHash(state)});
      return;
    }
    case "roundtrip": {
      const before = battle.toJSON();
      const beforeHash = stateHash(before);
      battle = Sim.Battle.fromJSON(before);
      const after = battle.toJSON();
      const afterHash = stateHash(after);
      response(id, {
        summary: summary(),
        before_hash: beforeHash,
        after_hash: afterHash,
        equal: beforeHash === afterHash,
      });
      return;
    }
    case "reseed": {
      if (!battle) throw new Error("No battle has been created");
      if (message.seed === undefined) throw new Error("reseed requires seed");
      battle.resetRNG(message.seed);
      response(id, {summary: summary(), state_hash: stateHash(battle.toJSON())});
      return;
    }
    case "request":
      response(id, currentRequests());
      return;
    case "max_damage_choice": {
      const result = maxDamageChoice(String(message.side));
      response(id, result);
      return;
    }
    case "choose": {
      if (!battle) throw new Error("No battle has been created");
      const accepted = battle.choose(String(message.side), String(message.choice));
      const state = battle.toJSON();
      const choiceErrors = battle.sides.map((side) => ({
        id: side && side.id,
        error: side && side.choice ? side.choice.error || "" : "",
      }));
      response(id, {
        accepted: !!accepted,
        summary: summary(),
        state_hash: stateHash(state),
        log_tail: battle.log.slice(-32),
        choice_errors: choiceErrors,
      });
      return;
    }
    case "auto":
      if (!battle) throw new Error("No battle has been created");
      battle.makeChoices(...(message.choices || []));
      response(id, {summary: summary(), state_hash: stateHash(battle.toJSON())});
      return;
    default:
      throw new Error(`Unknown bridge operation: ${op}`);
  }
}

const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
input.on("line", (line) => {
  if (!line.trim()) return;
  let message;
  try {
    message = JSON.parse(line);
    handle(message);
  } catch (error) {
    process.stdout.write(JSON.stringify({
      id: message && message.id,
      ok: false,
      error: String(error && error.stack ? error.stack : error),
    }) + "\n");
  }
});
