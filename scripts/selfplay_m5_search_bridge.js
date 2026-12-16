#!/usr/bin/env node
"use strict";
// Pinned Showdown bridge for Milestone 5 simultaneous matrix-game search.
// Reconstructs zero-leakage actor-visible OTS worlds strictly from public transcript,
// searcher's own team/channel, published OTS sheet, and sampled hidden state:
//   - Opponent EVs (from training PointPrior) & unrevealed back-line + reserve order
//   - Opponent HP strictly from searcher's public percentage fraction
//   - Private random timers on BOTH sides (sleep, confusion, lockedmove, partiallytrapped)
//     resampled from their public-history-conditioned posteriors
//   - Opponent move PP and move-restriction flags derived strictly from public transcript
//   - Cooperative + hard per-decision deadline enforcement inside eval_matrix
const path = require("path");
const readline = require("readline");
const {ReferenceBattle, loadEngine} = require("./selfplay_reference_env");
const {command, copy} = require("./selfplay_actions");

const root = path.resolve(process.argv[2]);
const Sim = loadEngine(root);
const {extractChannelMessages} = require(path.join(root, "dist/sim/battle"));

const envs = new Map();
const searchWorlds = new Map();

const toID = s => String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
const LOCKED_MOVES = new Set(["outrage", "thrash", "petaldance", "ragingfury"]);
const PARTIAL_TRAP_MOVES = new Set([
  "bind", "wrap", "firespin", "whirlpool", "sandtomb", "infestation",
  "clamp", "magmastorm", "snaptrap", "thundercage",
]);

function recomputeStats(battle, p, points, fraction) {
  p.set.evs = copy(points);
  const stats = battle.spreadModify(p.species.baseStats, p.set);
  if (p.species.maxHP) stats.hp = p.species.maxHP;
  p.baseStoredStats = stats;
  for (const key of Object.keys(p.storedStats)) p.storedStats[key] = stats[key];
  p.baseMaxhp = stats.hp;
  p.maxhp = stats.hp;
  if (fraction !== null) {
    p.hp = p.fainted || fraction <= 0 ? 0 : Math.min(stats.hp, Math.max(1, Math.round(fraction * stats.hp)));
  } else {
    p.hp = p.fainted ? 0 : stats.hp;
  }
  p.updateSpeed();
}

function parsePublicHistory(pubLines) {
  // Parse strictly channel-0 public lines to track publicly observable timer durations & move uses.
  // Keyed by `${sideNum}:${nickname}` (e.g. "0:r0" or "1:r2").
  const state = new Map();
  const getRec = ident => {
    const m = /^p([12])[ab]?: (.+)$/.exec(String(ident || "").trim());
    if (!m) return null;
    const key = `${Number(m[1]) - 1}:${m[2]}`;
    if (!state.has(key)) {
      state.set(key, {
        sleepTurns: 0, sleepRest: false,
        confActs: 0, confAxeKick: false,
        lockedTurns: 0, partialTurns: 0,
        moveUses: Object.create(null),
      });
    }
    return state.get(key);
  };

  for (const raw of pubLines) {
    if (!raw || raw[0] !== "|") continue;
    const parts = raw.split("|");
    const cmd = parts[1];
    if (cmd === "switch" || cmd === "drag" || cmd === "replace") {
      const rec = getRec(parts[2]);
      if (rec) {
        rec.confActs = 0;
        rec.confAxeKick = false;
        rec.lockedTurns = 0;
        rec.partialTurns = 0;
      }
    } else if (cmd === "-status") {
      const rec = getRec(parts[2]);
      if (rec && parts[3] === "slp") {
        rec.sleepTurns = 0;
        rec.sleepRest = raw.includes("move: Rest");
      }
    } else if (cmd === "-curestatus") {
      const rec = getRec(parts[2]);
      if (rec && parts[3] === "slp") {
        rec.sleepTurns = 0;
        rec.sleepRest = false;
      }
    } else if (cmd === "cant") {
      const rec = getRec(parts[2]);
      if (rec && parts[3] === "slp") rec.sleepTurns += 1;
    } else if (cmd === "-start") {
      const rec = getRec(parts[2]);
      if (rec && parts[3] === "confusion") {
        rec.confActs = 0;
        rec.confAxeKick = raw.includes("Axe Kick");
        if (raw.includes("[fatigue]")) rec.lockedTurns = 0;
      }
    } else if (cmd === "-end") {
      const rec = getRec(parts[2]);
      if (rec && parts[3] === "confusion") {
        rec.confActs = 0;
        rec.confAxeKick = false;
      } else if (rec && raw.includes("[partiallytrapped]")) {
        rec.partialTurns = 0;
      }
    } else if (cmd === "-activate") {
      const rec = getRec(parts[2]);
      if (rec && parts[3] === "confusion") {
        rec.confActs += 1;
      } else if (rec && parts[3] && parts[3].startsWith("move: ")) {
        const mid = toID(parts[3].slice(6));
        if (PARTIAL_TRAP_MOVES.has(mid)) rec.partialTurns += 1;
      }
    } else if (cmd === "move") {
      const rec = getRec(parts[2]);
      const mid = toID(parts[3]);
      if (rec && mid) {
        rec.moveUses[mid] = (rec.moveUses[mid] || 0) + 1;
        if (LOCKED_MOVES.has(mid)) rec.lockedTurns += 1;
      }
    }
  }
  return state;
}

function pickFrom(rng, values) {
  return values[rng.random(values.length)];
}

function sanitizeHiddenTimersAndRestrictions(battle, searcher, pubHistory, worldPrngSeed) {
  const foe = 1 - searcher;
  const hRng = new Sim.PRNG(worldPrngSeed);

  // 1. Overwrite private random timers on BOTH sides strictly from public history + world RNG.
  // Sort deterministically by (sideIndex, speciesBaseName) so order never depends on hidden slot order.
  for (let sIdx = 0; sIdx < 2; sIdx++) {
    const mons = [...battle.sides[sIdx].pokemon].sort((a, b) =>
      String(a.species.baseSpecies || a.species.name).localeCompare(String(b.species.baseSpecies || b.species.name))
    );
    for (const p of mons) {
      const rec = pubHistory.get(`${sIdx}:${p.set.name}`) || {
        sleepTurns: 0, sleepRest: false, confActs: 0, confAxeKick: false,
        lockedTurns: 0, partialTurns: 0, moveUses: Object.create(null),
      };

      // Private sleep countdown (Gen 9/Champions: startTime in {2,3,4}, Rest=3).
      if (p.status === "slp" && p.statusState) {
        const step = p.hasAbility("earlybird") ? 2 : 1;
        if (rec.sleepRest) {
          p.statusState.startTime = 3;
          p.statusState.time = Math.max(1, 3 - rec.sleepTurns * step);
        } else {
          const valid = [2, 3, 4].filter(st => st - rec.sleepTurns * step >= 1);
          const st = pickFrom(hRng, valid.length ? valid : [2, 3, 4]);
          p.statusState.startTime = st;
          p.statusState.time = Math.max(1, st - rec.sleepTurns * step);
        }
      }

      // Private confusion countdown (time in {2..5}, Axe Kick {3..5}).
      if (p.volatiles && p.volatiles.confusion) {
        const minT = rec.confAxeKick ? 3 : 2;
        const cands = [];
        for (let t = minT; t <= 5; t++) if (t - rec.confActs >= 1) cands.push(t);
        const initT = pickFrom(hRng, cands.length ? cands : [minT]);
        p.volatiles.confusion.time = Math.max(1, initT - rec.confActs);
      }

      // Private locked-move countdown (Outrage/Thrash/Petal Dance: trueDuration in {2,3}).
      if (p.volatiles && p.volatiles.lockedmove) {
        const valid = [2, 3].filter(td => td - rec.lockedTurns >= 1);
        const td = pickFrom(hRng, valid.length ? valid : [2]);
        p.volatiles.lockedmove.trueDuration = Math.max(1, td - rec.lockedTurns);
      }

      // Private partiallytrapped duration ({5,6} unless Grip Claw).
      if (p.volatiles && p.volatiles.partiallytrapped) {
        const src = p.volatiles.partiallytrapped.source;
        if (!src || !src.hasItem || !src.hasItem("gripclaw")) {
          const valid = [5, 6].filter(d => d - rec.partialTurns >= 1);
          const dur = pickFrom(hRng, valid.length ? valid : [5]);
          p.volatiles.partiallytrapped.duration = Math.max(1, dur - rec.partialTurns);
          if (typeof p.volatiles.partiallytrapped.time === "number") {
            p.volatiles.partiallytrapped.time = Math.max(1, dur - rec.partialTurns);
          }
        }
      }

      // 2. For opponent Pokemon, derive move PP and rebuild move-restriction/trap flags strictly from sanitized state.
      if (sIdx === foe) {
        p.trapped = false;
        p.maybeTrapped = false;
        p.maybeDisabled = false;
        p.maybeLocked = false;
        for (const ms of p.moveSlots || []) {
          ms.disabled = false;
          ms.disabledSource = "";
          const used = rec.moveUses[ms.id] || 0;
          ms.pp = Math.max(0, ms.maxpp - used);
        }
        if (p.isActive && !p.fainted) {
          battle.runEvent("TrapPokemon", p);
          battle.runEvent("DisableMove", p);
          for (const ms of p.moveSlots || []) {
            const activeMove = battle.dex.getActiveMove(ms.id);
            battle.singleEvent("DisableMove", activeMove, null, p);
            if (activeMove.flags && activeMove.flags.cantusetwice && p.lastMove && p.lastMove.id === ms.id) {
              p.disableMove(p.lastMove.id);
            }
          }
        }
      }
    }
  }
}

function buildActorVisibleWorld(env, searcher, w) {
  if (env.mode !== "ots") throw Error("Actor-visible search worlds require OTS mode");
  const s = env.snapshot();
  const foe = 1 - searcher;
  if (w.prng) s.battle.prng = w.prng;

  const wEnv = Object.create(ReferenceBattle.prototype);
  wEnv.Sim = Sim;
  wEnv.format = s.format_id;
  wEnv.restore(s);

  const battle = wEnv.battle;
  const foeSide = battle.sides[foe];
  const rosters = wEnv.rosters[foe];
  const byId = Object.fromEntries(rosters.map(r => [r.id, r]));

  // Parse public channel-0 transcript BEFORE mutating battle.log.
  const pubLines = extractChannelMessages(battle.log.join("\n"), [0])[0] || [];
  const pubHistory = parsePublicHistory(pubLines);

  // Replace unrevealed brought opponent members with sampled back line from unrevealed OTS sheet.
  const keep = new Set(w.revealed);
  const incoming = w.back.filter(id => !keep.has(id));
  let next = 0;
  foeSide.pokemon.forEach((p, i) => {
    if (keep.has(p.set.name)) return;
    if (p.isActive || p.hp < p.maxhp || p.status) {
      throw Error("World cannot replace a publicly seen opposing member");
    }
    const id = incoming[next++];
    const fresh = new Sim.Pokemon(copy(byId[id].set), foeSide);
    fresh.position = i;
    foeSide.pokemon[i] = fresh;
  });
  if (next !== incoming.length) throw Error("Sampled back line does not fit brought team");
  // Canonicalize foeSide.team so serialized team string never leaks original hidden reserve order.
  foeSide.team = foeSide.pokemon.map(p => p.set);

  // Replace all opponent stat points with prior samples; set revealed HP strictly from public fraction.
  for (const p of foeSide.pokemon) {
    recomputeStats(battle, p, w.points[p.set.name], keep.has(p.set.name) ? w.fractions[p.set.name] : null);
  }
  for (const r of rosters) {
    r.set.evs = copy(w.points[r.id]);
    const stats = battle.spreadModify(battle.dex.species.get(r.set.species).baseStats, r.set);
    r.initial_hp = stats.hp;
    r.initial_stats = stats;
  }

  // Overwrite ALL private random timers (sleep/confusion/lockedmove/partialtrap) and foe move restrictions/PP!
  sanitizeHiddenTimersAndRestrictions(battle, searcher, pubHistory, w.hidden_prng || w.prng);

  // Strip opponent's private |split| lines from battle.log so world clones hold only searcher-visible log!
  const searcherVisLog = extractChannelMessages(battle.log.join("\n"), [searcher + 1])[searcher + 1] || [];
  battle.log = searcherVisLog;

  // Rebuild foe's activeRequest purely from the sanitized world battle (do NOT leak private s.requests[foe] flags!).
  const freshFoe = battle.getRequests("move")[foe];
  const rqid = s.requests[foe]?.rqid || battle.rqid;
  battle.sides[foe].activeRequest = freshFoe ? {...freshFoe, rqid} : s.requests[foe];

  // Prepare clean snapshot JSON with null activeRequest tombstones for fast cloning per matrix cell.
  const reqs = [copy(battle.sides[0].activeRequest), copy(battle.sides[1].activeRequest)];
  battle.sides[0].activeRequest = null;
  battle.sides[1].activeRequest = null;
  const battleJson = battle.toJSON();
  battle.sides[0].activeRequest = reqs[0];
  battle.sides[1].activeRequest = reqs[1];

  // Extract foe's channel packet using strictly channel-0 public lines so no pre-world exact HP leaks!
  const foeView = wEnv.view(foe);
  const foeReq = foeView.request;
  let foeCommands = [];
  if (foeReq.requires_action) {
    const foeChoices = foeReq.phase === "preview"
      ? foeReq.preview_orders.map(order => ({decision_id: foeReq.decision_id, order}))
      : foeReq.legal_pairs.map(codes => ({decision_id: foeReq.decision_id, codes}));
    foeCommands = foeChoices.map(ch => command(wEnv, foe, foeReq, ch));
  }
  const foeOwnTeam = Sim.Teams.pack(rosters.map(m => m.set));

  return {
    battleJson,
    reqs,
    baseLogLen: battle.log.length,
    foePacket: {
      lines: pubLines,
      request: reqs[foe],
      commands: foeCommands,
      own_team: foeOwnTeam,
      requires_action: foeReq.requires_action,
      phase: foeReq.phase,
    },
  };
}

function cloneBattle(worldEntry) {
  const b = Sim.Battle.fromJSON(structuredClone(worldEntry.battleJson));
  b.sides[0].activeRequest = structuredClone(worldEntry.reqs[0]);
  b.sides[1].activeRequest = structuredClone(worldEntry.reqs[1]);
  return b;
}

function busyWaitMs(ms) {
  if (!ms || ms <= 0) return;
  const end = performance.now() + ms;
  while (performance.now() < end) {
    // Intentional deterministic stall used only by deadline-enforcement regression tests.
  }
}

function run(op) {
  if (op.op === "reset") {
    const env = new ReferenceBattle(Sim, op.config);
    envs.set(op.id, env);
    return {views: env.views()};
  }
  if (op.op === "test_stall") {
    busyWaitMs(op.delay_ms || 0);
    return {stalled: true};
  }
  const env = envs.get(op.id);
  if (!env) throw Error("Unknown env id: " + op.id);

  if (op.op === "player_channel") {
    const visible = extractChannelMessages(env.battle.log.slice(op.cursor).join("\n"), [op.side + 1]);
    const view = env.view(op.side);
    const req = view.request;
    let commands = [];
    if (req.requires_action) {
      const choices = req.phase === "preview"
        ? req.preview_orders.map(order => ({decision_id: req.decision_id, order}))
        : req.legal_pairs.map(codes => ({decision_id: req.decision_id, codes}));
      commands = choices.map(choice => command(env, op.side, req, choice));
    }
    return {
      lines: visible[op.side + 1] || [],
      next_cursor: env.battle.log.length,
      request: env.battle.sides[op.side].activeRequest,
      commands,
      own_team: op.cursor === 0 ? Sim.Teams.pack(env.rosters[op.side].map(m => m.set)) : null,
      phase: req.phase,
      requires_action: req.requires_action,
    };
  }

  if (op.op === "world_public_info") {
    // Strictly actor-visible OTS metadata only: NO opponent EVs, NO unrevealed back-line ids!
    const searcher = op.searcher;
    const foe = 1 - searcher;
    if (env.mode !== "ots") throw Error("world_public_info requires OTS mode");
    const foeSheet = env.rosters[foe].map(r => ({
      id: r.id,
      species: r.set.species,
      nature: r.set.nature,
    }));
    const revealedCreatures = [];
    for (const c of Object.values(env.knowledge[searcher].creatures)) {
      if (c.side !== "foe") continue;
      const hp = c.hp;
      revealedCreatures.push({
        species: c.species,
        fraction: hp.fainted ? 0.0 : Number(hp.fraction),
      });
    }
    const foeReq = env.battle.sides[foe].activeRequest;
    const searcherReq = env.battle.sides[searcher].activeRequest;
    const simultaneousMove = Boolean(
      searcherReq && !searcherReq.wait && searcherReq.active &&
      foeReq && !foeReq.wait && foeReq.active
    );
    return {
      brought_count: env.battle.sides[foe].pokemon.length,
      foe_sheet: foeSheet,
      revealed_creatures: revealedCreatures,
      turn: env.battle.turn,
      simultaneous_move: simultaneousMove,
    };
  }

  if (op.op === "open_worlds") {
    const searcher = op.searcher;
    const built = op.worlds.map(w => buildActorVisibleWorld(env, searcher, w));
    searchWorlds.set(op.id, {searcher, entries: built});
    return {
      foe_packets: built.map(e => e.foePacket),
    };
  }

  if (op.op === "eval_matrix") {
    const tStart = performance.now();
    const deadlineMs = typeof op.deadline_ms === "number" ? op.deadline_ms : 60000;
    const testCellDelayMs = typeof op.test_cell_delay_ms === "number" ? op.test_cell_delay_ms : 0;
    const bundle = searchWorlds.get(op.id);
    if (!bundle) throw Error("No search worlds opened for " + op.id);
    const searcher = bundle.searcher;
    const foe = 1 - searcher;
    const pSearcher = searcher === 0 ? "p1" : "p2";
    const pFoe = foe === 0 ? "p1" : "p2";
    const rowCmds = op.row_cmds;
    const colCmdsPerWorld = op.col_cmds_per_world;
    const chanceSeeds = op.chance_seeds; // [W][C][4]
    const results = [];

    for (let w = 0; w < bundle.entries.length; w++) {
      const entry = bundle.entries[w];
      const colCmds = colCmdsPerWorld[w];
      const wSeeds = chanceSeeds[w];
      for (let r = 0; r < rowCmds.length; r++) {
        for (let c = 0; c < colCmds.length; c++) {
          for (let d = 0; d < wSeeds.length; d++) {
            if (performance.now() - tStart >= deadlineMs) {
              return {timed_out: true, cells: results, elapsed_ms: performance.now() - tStart};
            }
            if (testCellDelayMs > 0) busyWaitMs(testCellDelayMs);
            const b = cloneBattle(entry);
            b.prng = new Sim.PRNG(wSeeds[d]);
            const okS = b.sides[searcher].choose(rowCmds[r]) && b.sides[searcher].isChoiceDone();
            const okF = okS && b.sides[foe].choose(colCmds[c]) && b.sides[foe].isChoiceDone();
            if (!okF || !b.allChoicesDone()) {
              results.push({ok: false});
              continue;
            }
            b.commitChoices();
            if (b.ended) {
              let reward = 0;
              if (b.winner === pSearcher) reward = 1;
              else if (b.winner === pFoe) reward = -1;
              results.push({ok: true, ended: true, reward});
            } else {
              const delta = extractChannelMessages(b.log.slice(entry.baseLogLen).join("\n"), [searcher + 1])[searcher + 1] || [];
              results.push({
                ok: true,
                ended: false,
                delta_lines: delta,
                request: b.sides[searcher].activeRequest,
              });
            }
          }
        }
      }
    }
    return {timed_out: false, cells: results, elapsed_ms: performance.now() - tStart};
  }

  if (op.op === "drop_worlds") {
    searchWorlds.delete(op.id);
    return {dropped: true};
  }

  if (op.op === "step") {
    searchWorlds.delete(op.id);
    return env.step(op.choices);
  }

  if (op.op === "full_log") {
    const pub = extractChannelMessages(env.battle.log.join("\n"), [0])[0] || [];
    return {log: pub.join("\n"), winner: env.battle.winner, turn: env.battle.turn};
  }

  if (op.op === "close") {
    searchWorlds.delete(op.id);
    envs.delete(op.id);
    return {closed: true};
  }

  if (op.op === "test_mutate_hidden") {
    // Test-only fixture helper to perturb private engine fields while keeping public player_channel identical.
    const side = env.battle.sides[op.side];
    const mon = side.active[op.slot || 0];
    if (op.sleep_time !== undefined) {
      if (mon.status !== "slp") mon.setStatus("slp", mon);
      mon.statusState.time = op.sleep_time;
      mon.statusState.startTime = op.sleep_time;
    }
    if (op.confusion_time !== undefined) {
      if (!mon.volatiles.confusion) mon.addVolatile("confusion", mon);
      mon.volatiles.confusion.time = op.confusion_time;
    }
    if (op.disable_slot0) {
      mon.moveSlots[0].disabled = true;
      mon.moveSlots[0].disabledSource = "hidden";
      mon.moveSlots[0].pp = 1;
      mon.trapped = true;
    }
    if (op.exact_hp_fraction !== undefined) {
      mon.hp = Math.max(1, Math.round(op.exact_hp_fraction * mon.maxhp));
      // Record matching quantized public percentage in searcher's knowledge without leaking exact HP.
      const pct = Math.max(1, Math.min(100, Math.floor((100 * mon.hp) / mon.maxhp)));
      const searcherK = env.knowledge[1 - op.side];
      for (const c of Object.values(searcherK.creatures)) {
        if (c.side === "foe" && c.species === mon.species.name) {
          c.hp = {fainted: false, fraction: pct / 100, fraction_interval: [pct / 100, (pct + 1) / 100], exact: null, status: mon.status || ""};
        }
      }
    }
    return {mutated: true};
  }

  throw Error("Unsupported op: " + op.op);
}

const rl = readline.createInterface({input: process.stdin});
rl.on("line", line => {
  let rid = null;
  try {
    const msg = JSON.parse(line);
    rid = msg?.rid ?? null;
    const results = msg.operations.map(op => {
      try { return {ok: true, result: run(op)}; }
      catch (e) { return {ok: false, error: String(e.stack || e.message)}; }
    });
    process.stdout.write(JSON.stringify({rid, results}) + "\n");
  } catch (e) {
    process.stdout.write(JSON.stringify({rid, error: String(e.message)}) + "\n");
  }
});
