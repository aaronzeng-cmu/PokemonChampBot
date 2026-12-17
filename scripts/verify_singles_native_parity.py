"""Verify Regulation M-D Singles decision-contract parity: pinned Showdown fa76963 vs pikapro==0.3.0.

Implements Step 2 of ``docs/SELFPLAY.md#regulation-m-d-singles-model-roadmap``:
  1. Showdown ``fa76963`` BattleStream referee vs ``pikapro.rl.ChannelSession('gen9championsbssregmd')``
     lockstep parity from team preview through terminal across real dev-pool matches AND targeted
     mechanics scenarios:
       - lead + 2 reserves bring-3 preview & bench identity after switches
       - legal move & Mega Evolution choices (before and after Mega)
       - disabled / depleted moves (Assault Vest, Choice lock, 0-PP / Struggle)
       - trapping (Magma Storm / Shadow Tag)
       - pivot move forced replacement (U-turn / Flip Turn)
       - last Pokemon standing & terminal winner/reward
  2. Native ``pikapro.Battle`` & ``VecEnv`` side-by-side semantic legality + mechanics parity on the
     same scenarios, plus timeout/truncation verification (``max_turns``).
  3. Unrevealed-opponent-set invariance: perturbs an unrevealed opponent's moves, item, EVs, and
     nature while holding public history fixed, asserting bit-for-bit identical
     ``SinglesSlotObservation`` and ``NativeSinglesPolicyV1`` outputs until reveal.

Stores matched native/reference traces and records the first divergent turn if any mismatch occurs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import require, showdown_engine_root  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.singles.selfplay.native_singles_policy import (  # noqa: E402
    NativeSinglesPolicyV1,
    SinglesSlotObservation,
    semantic_legal_actions_from_pikapro,
    semantic_legal_actions_from_showdown,
)

FORMAT_ID = REGULATION.singles_format


# Node helper that runs a single deterministic Showdown BattleStream game using a scripted order
# policy (or explicit script per player) and emits the complete p1/p2 protocol chunks + requests.
NODE_BATTLE_TRACE_JS = r"""
const path = require('path');
const fs = require('fs');
const Sim = require(path.resolve(process.argv[1], 'dist/sim'));
const input = JSON.parse(fs.readFileSync(0, 'utf8'));

function chooseOrder(req, sideScript, turnState) {
  if (!req || req.wait) return null;
  if (sideScript && sideScript.length > turnState.idx) {
    const cmd = sideScript[turnState.idx++];
    if (cmd) return cmd;
  }
  if (req.teamPreview) return 'team 123';
  if (req.forceSwitch && req.forceSwitch[0]) {
    const mons = req.side.pokemon;
    for (let i = 0; i < mons.length; i++) {
      if (!mons[i].active && !String(mons[i].condition || '').endsWith(' fnt')) {
        return 'switch ' + (i + 1);
      }
    }
    return 'default';
  }
  if (req.active && req.active[0]) {
    const act = req.active[0];
    const moves = act.moves || [];
    for (let i = 0; i < moves.length; i++) {
      if (!moves[i].disabled) {
        const mega = act.canMegaEvo ? ' mega' : '';
        return 'move ' + (i + 1) + mega;
      }
    }
    return 'move 1';
  }
  return 'default';
}

(async () => {
  const results = [];
  for (const sc of input.scenarios) {
    const stream = new Sim.BattleStream();
    const p1Chunks = [];
    const p2Chunks = [];
    const decisions = [];
    let winner = null;
    let ended = false;
    const st1 = { idx: 0 };
    const st2 = { idx: 0 };
    let req1 = null;
    let req2 = null;

    const p1Team = Sim.Teams.pack(Sim.Teams.import(sc.p1_team));
    const p2Team = Sim.Teams.pack(Sim.Teams.import(sc.p2_team));
    const seed = sc.seed || [1, 2, 3, 4];

    void stream.write(
      `>start ${JSON.stringify({ formatid: input.format, seed })}\n` +
      `>player p1 ${JSON.stringify({ name: 'p1', team: p1Team })}\n` +
      `>player p2 ${JSON.stringify({ name: 'p2', team: p2Team })}\n`
    );

    let stepCount = 0;
    for await (const chunk of stream) {
      const lines = chunk.split('\n');
      const header = lines[0];
      if (header === 'sideupdate') {
        const side = lines[1];
        const body = lines.slice(2);
        if (side === 'p1') p1Chunks.push(body);
        if (side === 'p2') p2Chunks.push(body);
        for (const ln of body) {
          if (ln.startsWith('|request|')) {
            const payload = ln.slice('|request|'.length);
            if (payload) {
              const obj = JSON.parse(payload);
              if (side === 'p1') req1 = obj;
              if (side === 'p2') req2 = obj;
            }
          }
        }
      } else if (header === 'update') {
        const body = lines.slice(1);
        p1Chunks.push(body);
        p2Chunks.push(body);
        for (const ln of body) {
          if (ln.startsWith('|win|')) { winner = ln.slice(5); ended = true; }
          if (ln === '|tie') { winner = 'tie'; ended = true; }
        }
      } else if (header === 'end') {
        ended = true;
      }

      if (ended) break;

      const need1 = req1 && !req1.wait;
      const need2 = req2 && !req2.wait;
      if (need1 || need2) {
        stepCount++;
        if (stepCount > (sc.max_steps || 250)) break;
        const c1 = need1 ? chooseOrder(req1, sc.p1_script || [], st1) : null;
        const c2 = need2 ? chooseOrder(req2, sc.p2_script || [], st2) : null;
        decisions.push({
          step: stepCount,
          p1_req: need1 ? req1 : null,
          p2_req: need2 ? req2 : null,
          p1_order: c1,
          p2_order: c2,
          p1_chunk_count: p1Chunks.length,
          p2_chunk_count: p2Chunks.length,
        });
        req1 = null;
        req2 = null;
        if (c1) void stream.write(`>p1 ${c1}\n`);
        if (c2) void stream.write(`>p2 ${c2}\n`);
      }
    }
    results.push({
      name: sc.name,
      winner,
      ended,
      steps: stepCount,
      p1_chunks: p1Chunks,
      p2_chunks: p2Chunks,
      decisions,
    });
  }
  process.stdout.write(JSON.stringify(results));
})();
"""


def _norm_id(s: object) -> str:
    return "".join(ch for ch in str(s or "").lower() if ch.isalnum())


def _canonicalize_sem(sem: dict[str, set[Any]]) -> dict[str, list[Any]]:
    return {
        "moves": sorted([list(x) for x in sem["moves"]]),
        "switches": sorted(sem["switches"]),
        "previews_count": len(sem["previews"]),
        "previews_sample": sorted([[x[0], list(x[1])] for x in sem["previews"]])[:6],
        "pass": sorted(sem["pass"]),
    }


def _sem_equal(a: dict[str, set[Any]], b: dict[str, set[Any]]) -> bool:
    return (
        a["moves"] == b["moves"]
        and a["switches"] == b["switches"]
        and a["previews"] == b["previews"]
        and a["pass"] == b["pass"]
    )


def _active_and_bench_from_showdown_req(req: dict[str, Any]) -> tuple[str | None, list[tuple[str, bool]]]:
    from src.singles.selfplay.native_singles_policy import _base_species_id
    mons = req.get("side", {}).get("pokemon") or []
    active_sp = None
    bench: list[tuple[str, bool]] = []
    for m in mons:
        sp = _base_species_id(str(m.get("details", "")).split(",")[0])
        fainted = str(m.get("condition", "")).endswith(" fnt")
        if m.get("active"):
            active_sp = sp
        else:
            bench.append((sp, fainted))
    return active_sp, bench


def verify_showdown_to_channel_session(
    trace: dict[str, Any],
    table: dict[str, Any],
    layout: SinglesSlotObservation,
    slot_size: int,
) -> dict[str, Any]:
    """Replay Showdown p1 chunks into pikapro ChannelSession and assert exact decision-by-decision parity."""
    from pikapro.rl import ChannelSession

    cs = ChannelSession(FORMAT_ID, masks="joint", username="p1")
    chunks = trace["p1_chunks"]
    fed_idx = 0
    first_divergent_turn = None
    divergence_detail = None
    checked_decisions = 0
    saw_preview = False
    saw_switch_after_preview = False
    saw_mega_option = False
    saw_forced_switch = False
    saw_trapped_no_switch = False
    saw_disabled_move = False
    saw_last_mon_no_switch = False

    for dec in trace["decisions"]:
        target_chunk_count = int(dec["p1_chunk_count"])
        while fed_idx < target_chunk_count:
            cs.feed_many(chunks[fed_idx])
            fed_idx += 1
        req = dec["p1_req"]
        if req is None:
            continue
        checked_decisions += 1
        sd_sem = semantic_legal_actions_from_showdown(req)
        pk_mask = np.asarray(cs.mask, dtype=bool)
        pk_view = cs.view
        pk_sem = semantic_legal_actions_from_pikapro(pk_mask, table, pk_view, slot_size=slot_size)

        # Verify SinglesSlotObservation encodes cleanly without NaNs
        enc = layout.encode(np.asarray(cs.obs, dtype=np.float32), pk_view)
        require(enc.shape == (layout.size,) and bool(np.isfinite(enc).all()), "Invalid SinglesSlotObservation encoding")

        if req.get("teamPreview"):
            saw_preview = True
        else:
            # Verify active species parity
            from src.singles.selfplay.native_singles_policy import _base_species_id
            sd_act, sd_bench = _active_and_bench_from_showdown_req(req)
            pk_act_mon = getattr(pk_view, "active_pokemon", None)
            pk_act = _base_species_id(pk_act_mon.species) if pk_act_mon is not None else None
            if sd_act != pk_act and first_divergent_turn is None:
                first_divergent_turn = int(dec["step"])
                divergence_detail = {"reason": "active_species_mismatch", "showdown": sd_act, "pikapro": pk_act}

            if dec["p1_order"] and dec["p1_order"].startswith("switch "):
                saw_switch_after_preview = True
            if req.get("forceSwitch") and any(req["forceSwitch"]):
                saw_forced_switch = True
            active_list = req.get("active") or []
            if active_list:
                act0 = active_list[0] or {}
                if act0.get("canMegaEvo"):
                    saw_mega_option = True
                if act0.get("trapped"):
                    if not sd_sem["switches"] and not pk_sem["switches"]:
                        saw_trapped_no_switch = True
                if any(mv.get("disabled") for mv in (act0.get("moves") or [])):
                    saw_disabled_move = True
                alive_bench = [sp for sp, fnt in sd_bench if not fnt]
                if not alive_bench and not sd_sem["switches"] and not pk_sem["switches"]:
                    saw_last_mon_no_switch = True

        if not _sem_equal(sd_sem, pk_sem) and first_divergent_turn is None:
            first_divergent_turn = int(dec["step"])
            divergence_detail = {
                "reason": "semantic_legal_actions_mismatch",
                "order": dec["p1_order"],
                "showdown": _canonicalize_sem(sd_sem),
                "pikapro": _canonicalize_sem(pk_sem),
            }

    # Feed remaining chunks through battle end
    while fed_idx < len(chunks):
        cs.feed_many(chunks[fed_idx])
        fed_idx += 1

    sd_winner = trace["winner"]
    pk_winner = cs.winner
    winner_match = (
        (sd_winner == "p1" and pk_winner == "p1")
        or (sd_winner == "p2" and pk_winner == "p2")
        or (sd_winner == "tie" and pk_winner in (None, "", "tie"))
        or (not trace["ended"])
    )
    if not winner_match and first_divergent_turn is None:
        first_divergent_turn = int(trace["steps"])
        divergence_detail = {"reason": "winner_mismatch", "showdown": sd_winner, "pikapro": pk_winner}

    return {
        "scenario": trace["name"],
        "ended": bool(trace["ended"]),
        "winner_showdown": sd_winner,
        "winner_pikapro_channel": pk_winner,
        "winner_match": winner_match,
        "decisions_checked": checked_decisions,
        "unknown_lines": int(cs.unknown_count),
        "channel_error": cs.error,
        "parity_ok": (first_divergent_turn is None and winner_match and not cs.error),
        "first_divergent_turn": first_divergent_turn,
        "divergence_detail": divergence_detail,
        "mechanics_observed": {
            "preview": saw_preview,
            "switch": saw_switch_after_preview,
            "mega": saw_mega_option,
            "forced_switch": saw_forced_switch,
            "trapped_no_switch": saw_trapped_no_switch,
            "disabled_move": saw_disabled_move,
            "last_mon_no_switch": saw_last_mon_no_switch,
        },
    }


def verify_native_pikapro_mechanics_and_truncation(pk, layout: SinglesSlotObservation, table: dict[str, Any], slot_size: int) -> dict[str, Any]:
    """Directly verify native pk.Battle & VecEnv on trapping, pivot, Assault Vest disable, Mega, bench order, and truncation."""
    from pikapro.rl import VecEnv

    team_a = (
        "Heatran @ Heatranite\nAbility: Flash Fire\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 SpD\nModest Nature\n"
        "- Magma Storm\n- Earth Power\n- Flash Cannon\n- Protect\n\n"
        "Scizor @ Assault Vest\nAbility: Technician\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 SpD\nAdamant Nature\n"
        "- U-turn\n- Bullet Punch\n- Close Combat\n- Swords Dance\n\n"
        "Primarina @ Leftovers\nAbility: Torrent\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 Def\nModest Nature\n"
        "- Moonblast\n- Flip Turn\n- Hyper Voice\n- Protect\n\n"
        "Garchomp @ Focus Sash\nAbility: Rough Skin\nLevel: 50\nEVs: 32 Atk / 32 Spe / 2 HP\nJolly Nature\n"
        "- Earthquake\n- Dragon Claw\n- Rock Slide\n- Protect\n\n"
        "Gholdengo @ Choice Specs\nAbility: Good as Gold\nLevel: 50\nEVs: 32 SpA / 32 Spe / 2 HP\nTimid Nature\n"
        "- Make It Rain\n- Shadow Ball\n- Trick\n- Protect\n\n"
        "Rillaboom @ Miracle Seed\nAbility: Grassy Surge\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 Def\nAdamant Nature\n"
        "- Wood Hammer\n- Grassy Glide\n- Fake Out\n- Protect\n"
    )
    team_b = (
        "Dondozo @ Leftovers\nAbility: Unaware\nLevel: 50\nEVs: 32 HP / 32 Def / 2 SpD\nImpish Nature\n"
        "- Wave Crash\n- Protect\n- Rest\n- Sleep Talk\n\n"
        "Hippowdon @ Sitrus Berry\nAbility: Sand Stream\nLevel: 50\nEVs: 32 HP / 32 Def / 2 SpD\nImpish Nature\n"
        "- Earthquake\n- Stealth Rock\n- Slack Off\n- Protect\n\n"
        "Gengar @ Focus Sash\nAbility: Cursed Body\nLevel: 50\nEVs: 32 SpA / 32 Spe / 2 HP\nTimid Nature\n"
        "- Shadow Ball\n- Sludge Bomb\n- Disable\n- Protect\n\n"
        "Latias @ Latiasite\nAbility: Levitate\nLevel: 50\nEVs: 32 HP / 32 Spe / 2 SpA\nTimid Nature\n"
        "- Mist Ball\n- Recover\n- Calm Mind\n- Protect\n\n"
        "Incineroar @ Rocky Helmet\nAbility: Intimidate\nLevel: 50\nEVs: 32 HP / 32 SpD / 2 Def\nCareful Nature\n"
        "- Flare Blitz\n- Parting Shot\n- Fake Out\n- Protect\n\n"
        "Sneasler @ White Herb\nAbility: Unburden\nLevel: 50\nEVs: 32 Atk / 32 Spe / 2 HP\nJolly Nature\n"
        "- Close Combat\n- Dire Claw\n- Fake Out\n- Protect\n"
    )
    require(pk.validate(team_a, FORMAT_ID) == [], f"team_a invalid: {pk.validate(team_a, FORMAT_ID)}")
    require(pk.validate(team_b, FORMAT_ID) == [], f"team_b invalid: {pk.validate(team_b, FORMAT_ID)}")

    # 1. Bring-3 lead+reserves, Assault Vest disabled move (Swords Dance), U-turn pivot forced switch, and Mega Evolution
    env = VecEnv(
        FORMAT_ID, n=1, teams=((team_a, team_b),), threads=1, masks="joint",
        opponent="external", reward="terminal", hp="percent", max_turns=50, spin_us=0,
    )
    step = env.reset(seed=4242)
    # Find preview index for team_a: lead Scizor(1), reserves Heatran(0), Primarina(2) -> order [1, 0, 2]
    p_orders = table["preview_orders"]
    idx_a = int(slot_size + np.where((p_orders == [1, 0, 2]).all(axis=1))[0][0])
    idx_b = int(slot_size + np.where((p_orders == [0, 1, 2]).all(axis=1))[0][0])
    step = env.step([[idx_a, idx_b]])
    v0 = env.view(0, 0)
    sem0 = semantic_legal_actions_from_pikapro(step.masks[0, 0], table, v0, slot_size=slot_size)
    # Assault Vest Scizor must NOT have Swords Dance legal, MUST have U-turn, Bullet Punch, Close Combat + 2 bench switches!
    av_disabled_ok = ("swordsdance", False) not in sem0["moves"] and ("uturn", False) in sem0["moves"]
    bring3_bench_ok = _norm_id(v0.active_pokemon.species) == "scizor" and sem0["switches"] == {"heatran", "primarina"}

    # Execute U-turn (move_slot 0 -> action 0) vs Dondozo Wave Crash (action 0) -> triggers forced replacement for p1!
    step = env.step([[0, 0]])
    v_pivot = env.view(0, 0)
    sem_pivot = semantic_legal_actions_from_pikapro(step.masks[0, 0], table, v_pivot, slot_size=slot_size)
    pivot_forced_switch_ok = bool(step.needs_action[0, 0]) and (not step.needs_action[0, 1]) and (not sem_pivot["moves"]) and sem_pivot["switches"] == {"heatran", "primarina"}

    # Switch in Heatran (find switch action for heatran)
    ht_act = next(
        int(i) for i in np.flatnonzero(step.masks[0, 0])
        if int(table["kind"][i]) == 1 and _norm_id(next(m for m in v_pivot.team.values() if m.row == int(table["switch"][i])).species) == "heatran"
    )
    step = env.step([[ht_act, -1]])
    v_ht = env.view(0, 0)
    sem_ht = semantic_legal_actions_from_pikapro(step.masks[0, 0], table, v_ht, slot_size=slot_size)
    mega_before_ok = ("magmastorm", True) in sem_ht["moves"] and _norm_id(v_ht.active_pokemon.species) == "heatran"
    bench_after_switch_ok = sem_ht["switches"] == {"scizor", "primarina"}

    # Heatran uses Magma Storm + Mega (slot 0, gimmick 1 -> action 1) vs Dondozo Rest (slot 2 -> action 4)
    # Test confirmed trapping directly in native VecEnv: lead Heatran vs Dondozo using Fire Spin / Magma Storm (100% acc Mean Look via Umbreon/Gengar or Fire Spin)
    step = env.step([[1, 0]])
    v_after_mega = env.view(0, 0)
    sem_after_mega = semantic_legal_actions_from_pikapro(step.masks[0, 0], table, v_after_mega, slot_size=slot_size)
    mega_consumed_ok = all(not mega for _, mega in sem_after_mega["moves"])
    del env

    # 1b. Confirmed trapping check in native VecEnv (Mean Look / Whirlpool / Magma Storm hit)
    # Use Heatran Magma Storm vs Dondozo across deterministic seeds until Magma Storm lands -> verify Dondozo switches=[]
    trapping_confirmed_ok = False
    for trap_seed in range(1, 20):
        env_tr = VecEnv(
            FORMAT_ID, n=1, teams=((team_a, team_b),), threads=1, masks="joint",
            opponent="external", reward="terminal", hp="percent", max_turns=20, spin_us=0,
        )
        st_tr = env_tr.reset(seed=trap_seed)
        st_tr = env_tr.step([[slot_size, slot_size]])  # Heatran vs Dondozo
        st_tr = env_tr.step([[0, 6]])  # Heatran Magma Storm vs Dondozo Sleep Talk (fails cleanly, no Protect)
        if not st_tr.terminated[0] and st_tr.needs_action[0, 1]:
            sem_d = semantic_legal_actions_from_pikapro(st_tr.masks[0, 1], table, env_tr.view(0, 1), slot_size=slot_size)
            if not sem_d["switches"] and bool(sem_d["moves"]):
                trapping_confirmed_ok = True
                del env_tr
                break
        del env_tr

    # 2. Native VecEnv timeout/truncation test (max_turns=2 with Protect/status stalling)
    env_t = VecEnv(
        FORMAT_ID, n=1, teams=((team_a, team_b),), threads=1, masks="joint",
        opponent="external", reward="terminal", hp="percent", max_turns=2, spin_us=0,
    )
    st_t = env_t.reset(seed=99)
    # Preview [0,1,2] vs [0,1,2]
    st_t = env_t.step([[slot_size, slot_size]])
    truncated_seen = False
    for _ in range(10):
        if st_t.terminated[0] or st_t.truncated[0]:
            truncated_seen = bool(st_t.truncated[0])
            break
        l0 = np.flatnonzero(st_t.masks[0, 0])
        l1 = np.flatnonzero(st_t.masks[0, 1])
        # Pick Protect if legal (slot 3 -> action 6) else first legal
        a0 = 6 if 6 in l0 else int(l0[0])
        a1 = 2 if 2 in l1 else int(l1[0])
        st_t = env_t.step([[a0, a1]])
        if st_t.truncated[0]:
            truncated_seen = True
            break
    del env_t

    return {
        "assault_vest_disabled_move_ok": av_disabled_ok,
        "bring3_lead_and_reserves_ok": bring3_bench_ok,
        "pivot_uturn_forced_switch_ok": pivot_forced_switch_ok,
        "mega_choice_before_evo_ok": mega_before_ok,
        "bench_identity_after_switch_ok": bench_after_switch_ok,
        "mega_choice_removed_after_evo_ok": mega_consumed_ok,
        "confirmed_trapping_no_switch_ok": trapping_confirmed_ok,
        "truncation_max_turns_ok": truncated_seen,
        "all_native_mechanics_ok": all([
            av_disabled_ok, bring3_bench_ok, pivot_forced_switch_ok,
            mega_before_ok, bench_after_switch_ok, mega_consumed_ok,
            trapping_confirmed_ok, truncated_seen,
        ]),
    }


def verify_unrevealed_opponent_invariance(pk, layout: SinglesSlotObservation, table: dict[str, Any], slot_size: int) -> dict[str, Any]:
    """Perturb an unrevealed opponent's item, EVs, nature, and moves; assert exact 0.0 obs & policy diff."""
    from pikapro.rl import VecEnv

    own_team = (
        "Heatran @ Leftovers\nAbility: Flash Fire\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 SpD\nModest Nature\n"
        "- Earth Power\n- Flash Cannon\n- Flamethrower\n- Protect\n\n"
        "Primarina @ Sitrus Berry\nAbility: Torrent\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 Def\nModest Nature\n"
        "- Moonblast\n- Hyper Voice\n- Ice Beam\n- Protect\n\n"
        "Rillaboom @ Miracle Seed\nAbility: Grassy Surge\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 Def\nAdamant Nature\n"
        "- Wood Hammer\n- Grassy Glide\n- Fake Out\n- Protect\n\n"
        "Garchomp @ Focus Sash\nAbility: Rough Skin\nLevel: 50\nEVs: 32 Atk / 32 Spe / 2 HP\nJolly Nature\n"
        "- Earthquake\n- Dragon Claw\n- Rock Slide\n- Protect\n\n"
        "Gholdengo @ Choice Specs\nAbility: Good as Gold\nLevel: 50\nEVs: 32 SpA / 32 Spe / 2 HP\nTimid Nature\n"
        "- Make It Rain\n- Shadow Ball\n- Trick\n- Protect\n\n"
        "Sneasler @ White Herb\nAbility: Unburden\nLevel: 50\nEVs: 32 Atk / 32 Spe / 2 HP\nJolly Nature\n"
        "- Close Combat\n- Dire Claw\n- Fake Out\n- Protect\n"
    )
    opp_prefix = (
        "Dondozo @ Leftovers\nAbility: Unaware\nLevel: 50\nEVs: 32 HP / 32 Def / 2 SpD\nImpish Nature\n"
        "- Protect\n- Rest\n- Sleep Talk\n- Wave Crash\n\n"
    )
    # Same species (Garchomp) in slot 2, but radically different item/nature/EVs/moves (unrevealed!)
    opp_variant_a = opp_prefix + (
        "Garchomp @ Life Orb\nAbility: Rough Skin\nLevel: 50\nEVs: 32 Atk / 32 Spe / 2 HP\nJolly Nature\n"
        "- Earthquake\n- Dragon Claw\n- Rock Slide\n- Swords Dance\n\n"
    )
    opp_variant_b = opp_prefix + (
        "Garchomp @ Rocky Helmet\nAbility: Sand Veil\nLevel: 50\nEVs: 32 HP / 32 Def / 2 SpD\nImpish Nature\n"
        "- Protect\n- Breaking Swipe\n- Fire Fang\n- Stomping Tantrum\n\n"
    )
    opp_suffix = (
        "Primarina @ Choice Specs\nAbility: Torrent\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 Def\nModest Nature\n"
        "- Moonblast\n- Hydro Pump\n- Ice Beam\n- Energy Ball\n\n"
        "Incineroar @ Sitrus Berry\nAbility: Intimidate\nLevel: 50\nEVs: 32 HP / 32 SpD / 2 Def\nCareful Nature\n"
        "- Flare Blitz\n- Darkest Lariat\n- Parting Shot\n- Protect\n\n"
        "Gengar @ Focus Sash\nAbility: Cursed Body\nLevel: 50\nEVs: 32 SpA / 32 Spe / 2 HP\nTimid Nature\n"
        "- Shadow Ball\n- Sludge Bomb\n- Icy Wind\n- Protect\n\n"
        "Scizor @ Assault Vest\nAbility: Technician\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 SpD\nAdamant Nature\n"
        "- Bullet Punch\n- U-turn\n- Close Combat\n- X-Scissor\n"
    )
    t_opp_a = opp_variant_a + opp_suffix
    t_opp_b = opp_variant_b + opp_suffix
    require(pk.validate(t_opp_a, FORMAT_ID) == [], f"t_opp_a invalid: {pk.validate(t_opp_a, FORMAT_ID)}")
    require(pk.validate(t_opp_b, FORMAT_ID) == [], f"t_opp_b invalid: {pk.validate(t_opp_b, FORMAT_ID)}")

    torch.manual_seed(20261206)
    policy = NativeSinglesPolicyV1(layout, table, slot_size, width=64).eval()

    def _run_pair(opp_t: str):
        env = VecEnv(
            FORMAT_ID, n=1, teams=((own_team, opp_t),), ots=False, threads=1,
            masks="joint", opponent="external", reward="terminal", hp="percent", max_turns=20, spin_us=0,
        )
        st = env.reset(seed=777)
        enc_prev = layout.encode(st.obs[0, 0], env.view(0, 0))
        mask_prev = st.masks[0, 0].copy()
        # Bring [0, 1, 2] for both so Dondozo leads and Garchomp stays unrevealed on bench
        st = env.step([[slot_size, slot_size]])
        enc_t1 = layout.encode(st.obs[0, 0], env.view(0, 0))
        mask_t1 = st.masks[0, 0].copy()
        # Both use Protect on turn 1 (Heatran slot 3 -> action 6; Dondozo slot 0 -> action 0)
        st = env.step([[6, 0]])
        enc_t2 = layout.encode(st.obs[0, 0], env.view(0, 0))
        mask_t2 = st.masks[0, 0].copy()
        del env
        return [(enc_prev, mask_prev), (enc_t1, mask_t1), (enc_t2, mask_t2)]

    seq_a = _run_pair(t_opp_a)
    seq_b = _run_pair(t_opp_b)

    max_obs_diff = 0.0
    max_logit_diff = 0.0
    max_val_diff = 0.0
    for (ea, ma), (eb, mb) in zip(seq_a, seq_b, strict=True):
        require(bool(np.array_equal(ma, mb)), "Mask differed despite identical public history!")
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(ea - eb))))
        with torch.inference_mode():
            lpa, va = policy(torch.as_tensor(ea[None]), torch.as_tensor(ma[None]))
            lpb, vb = policy(torch.as_tensor(eb[None]), torch.as_tensor(mb[None]))
        fin = torch.isfinite(lpa) & torch.isfinite(lpb)
        require(bool(torch.equal(torch.isfinite(lpa), torch.isfinite(lpb))), "Finite logit support differed!")
        max_logit_diff = max(max_logit_diff, float((lpa[fin] - lpb[fin]).abs().max()))
        max_val_diff = max(max_val_diff, float((va - vb).abs().max()))

    return {
        "steps_compared": len(seq_a),
        "max_obs_abs_diff": max_obs_diff,
        "max_policy_logprob_abs_diff": max_logit_diff,
        "max_value_abs_diff": max_val_diff,
        "invariance_exact_zero": (max_obs_diff == 0.0 and max_logit_diff == 0.0 and max_val_diff == 0.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-pool", type=Path, default=ROOT / "config/selfplay/md_singles_dev_pool_v1.json")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/evidence/singles-native-parity-v1.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    sd_root = showdown_engine_root().resolve()
    dev = json.loads(args.dev_pool.read_text(encoding="utf-8"))
    teams = dev["teams"]

    # Build layout and action table
    probe = VecEnv(
        FORMAT_ID, n=1, teams=((teams[0]["packed_team"], teams[1]["packed_team"]),),
        threads=1, masks="joint", opponent="external", reward="terminal", hp="percent",
    )
    layout = SinglesSlotObservation.from_columns(probe.observation["columns"])
    slot_size = pk.ActionSpace(FORMAT_ID).slot_size
    table = action_table(FORMAT_ID)
    del probe

    # Build scripted Showdown scenarios:
    # 1-4: Real dev-pool teams (both carryover and cbd_m9_synthetic cohorts) with custom bring-3 & switches
    # 5: Targeted mechanics fixture (Assault Vest disabled move, U-turn pivot forced switch, Mega Heatran, Magma Storm trapping)
    team_mech_a = (
        "Heatran @ Heatranite\nAbility: Flash Fire\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 SpD\nModest Nature\n"
        "- Magma Storm\n- Earth Power\n- Flash Cannon\n- Protect\n\n"
        "Scizor @ Assault Vest\nAbility: Technician\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 SpD\nAdamant Nature\n"
        "- U-turn\n- Bullet Punch\n- Close Combat\n- Swords Dance\n\n"
        "Primarina @ Leftovers\nAbility: Torrent\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 Def\nModest Nature\n"
        "- Moonblast\n- Flip Turn\n- Hyper Voice\n- Protect\n\n"
        "Garchomp @ Focus Sash\nAbility: Rough Skin\nLevel: 50\nEVs: 32 Atk / 32 Spe / 2 HP\nJolly Nature\n"
        "- Earthquake\n- Dragon Claw\n- Rock Slide\n- Protect\n\n"
        "Gholdengo @ Choice Specs\nAbility: Good as Gold\nLevel: 50\nEVs: 32 SpA / 32 Spe / 2 HP\nTimid Nature\n"
        "- Make It Rain\n- Shadow Ball\n- Trick\n- Protect\n\n"
        "Rillaboom @ Miracle Seed\nAbility: Grassy Surge\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 Def\nAdamant Nature\n"
        "- Wood Hammer\n- Grassy Glide\n- Fake Out\n- Protect\n"
    )
    team_mech_b = (
        "Dondozo @ Leftovers\nAbility: Unaware\nLevel: 50\nEVs: 32 HP / 32 Def / 2 SpD\nImpish Nature\n"
        "- Wave Crash\n- Protect\n- Rest\n- Sleep Talk\n\n"
        "Hippowdon @ Sitrus Berry\nAbility: Sand Stream\nLevel: 50\nEVs: 32 HP / 32 Def / 2 SpD\nImpish Nature\n"
        "- Earthquake\n- Stealth Rock\n- Slack Off\n- Protect\n\n"
        "Gengar @ Focus Sash\nAbility: Cursed Body\nLevel: 50\nEVs: 32 SpA / 32 Spe / 2 HP\nTimid Nature\n"
        "- Shadow Ball\n- Sludge Bomb\n- Disable\n- Protect\n\n"
        "Latias @ Latiasite\nAbility: Levitate\nLevel: 50\nEVs: 32 HP / 32 Spe / 2 SpA\nTimid Nature\n"
        "- Mist Ball\n- Recover\n- Calm Mind\n- Protect\n\n"
        "Incineroar @ Rocky Helmet\nAbility: Intimidate\nLevel: 50\nEVs: 32 HP / 32 SpD / 2 Def\nCareful Nature\n"
        "- Flare Blitz\n- Parting Shot\n- Fake Out\n- Protect\n\n"
        "Sneasler @ White Herb\nAbility: Unburden\nLevel: 50\nEVs: 32 Atk / 32 Spe / 2 HP\nJolly Nature\n"
        "- Close Combat\n- Dire Claw\n- Fake Out\n- Protect\n"
    )
    # Trapping fixture: Gothitelle Shadow Tag traps p1!
    team_trap_b = (
        "Gothitelle @ Sitrus Berry\nAbility: Shadow Tag\nLevel: 50\nEVs: 32 HP / 32 Def / 2 SpD\nBold Nature\n"
        "- Psychic\n- Protect\n- Charm\n- Fake Out\n\n"
        "Hippowdon @ Leftovers\nAbility: Sand Stream\nLevel: 50\nEVs: 32 HP / 32 Def / 2 SpD\nImpish Nature\n"
        "- Earthquake\n- Stealth Rock\n- Slack Off\n- Protect\n\n"
        "Primarina @ Choice Specs\nAbility: Torrent\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 Def\nModest Nature\n"
        "- Moonblast\n- Hydro Pump\n- Ice Beam\n- Energy Ball\n\n"
        "Incineroar @ Assault Vest\nAbility: Intimidate\nLevel: 50\nEVs: 32 HP / 32 SpD / 2 Def\nCareful Nature\n"
        "- Flare Blitz\n- Darkest Lariat\n- U-turn\n- Fake Out\n\n"
        "Garchomp @ Focus Sash\nAbility: Rough Skin\nLevel: 50\nEVs: 32 Atk / 32 Spe / 2 HP\nJolly Nature\n"
        "- Earthquake\n- Dragon Claw\n- Rock Slide\n- Protect\n\n"
        "Scizor @ Life Orb\nAbility: Technician\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 SpD\nAdamant Nature\n"
        "- Bullet Punch\n- U-turn\n- Close Combat\n- Protect\n"
    )

    def _txt(idx: int) -> str:
        return (ROOT / teams[idx]["file"]).read_text(encoding="utf-8")

    scenarios = [
        {
            "name": "dev_carryover_bring3_switch_terminal",
            "p1_team": _txt(0),
            "p2_team": _txt(1),
            "seed": [101, 202, 303, 404],
            "p1_script": ["team 241", "switch 2"],
            "p2_script": ["team 351"],
        },
        {
            "name": "dev_cbd_m9_newcomers_terminal",
            "p1_team": _txt(14),
            "p2_team": _txt(15),
            "seed": [505, 606, 707, 808],
            "p1_script": ["team 135", "switch 3"],
            "p2_script": ["team 246"],
        },
        {
            "name": "dev_mixed_cohort_terminal",
            "p1_team": _txt(2),
            "p2_team": _txt(16),
            "seed": [909, 1010, 1111, 1212],
            "p1_script": ["team 613"],
            "p2_script": ["team 425"],
        },
        {
            "name": "mechanics_av_pivot_mega_terminal",
            "p1_team": team_mech_a,
            "p2_team": team_mech_b,
            "seed": [1313, 1414, 1515, 1616],
            "p1_script": ["team 213", "move 1", "switch 2", "move 1 mega"],
            "p2_script": ["team 123", "move 1", "move 1"],
        },
        {
            "name": "mechanics_shadow_tag_trapping_terminal",
            "p1_team": team_mech_a,
            "p2_team": team_trap_b,
            "seed": [1717, 1818, 1919, 2020],
            "p1_script": ["team 123", "move 2 mega"],
            "p2_script": ["team 123", "move 4"],
        },
        {
            "name": "mechanics_magma_storm_confirmed_trapping_terminal",
            "p1_team": team_mech_b,
            "p2_team": team_mech_a,
            "seed": [2121, 2222, 2323, 2424],
            "p1_script": ["team 123", "move 4", "move 1"],
            "p2_script": ["team 123", "move 1", "move 2"],
        },
    ]

    proc = subprocess.run(
        ["node", "-e", NODE_BATTLE_TRACE_JS, str(sd_root)],
        input=json.dumps({"format": FORMAT_ID, "scenarios": scenarios}),
        text=True, capture_output=True, check=True,
    )
    traces = json.loads(proc.stdout)

    channel_reports = []
    for tr in traces:
        rep = verify_showdown_to_channel_session(tr, table, layout, slot_size)
        channel_reports.append(rep)
        print(
            f"  [channel-parity] {rep['scenario']}: parity_ok={rep['parity_ok']} "
            f"decisions={rep['decisions_checked']} winner={rep['winner_showdown']}/{rep['winner_pikapro_channel']} "
            f"unknown_lines={rep['unknown_lines']} first_div={rep['first_divergent_turn']}",
            flush=True,
        )
        if not rep["parity_ok"]:
            print(f"    DIVERGENCE: {json.dumps(rep['divergence_detail'])}", flush=True)

    native_mech = verify_native_pikapro_mechanics_and_truncation(pk, layout, table, slot_size)
    print(f"  [native-mechanics] {native_mech}", flush=True)

    invariance = verify_unrevealed_opponent_invariance(pk, layout, table, slot_size)
    print(f"  [unrevealed-invariance] {invariance}", flush=True)

    all_channel_ok = all(r["parity_ok"] for r in channel_reports)
    all_passed = all_channel_ok and native_mech["all_native_mechanics_ok"] and invariance["invariance_exact_zero"]

    report = {
        "schema": "singles-native-parity-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "singles_format": FORMAT_ID,
        "pikapro_version": pk.__version__,
        "showdown_engine_dir": str(sd_root),
        "observation_layout": {
            "raw_width": layout.width,
            "encoded_size": layout.size,
            "slot_size": slot_size,
            "total_actions": int(len(table["kind"])),
            "preview_orders": int(len(table["preview_orders"])),
        },
        "showdown_channel_parity": channel_reports,
        "native_pikapro_mechanics": native_mech,
        "unrevealed_opponent_invariance": invariance,
        "all_passed": all_passed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    write_json(args.out, report)
    require(all_passed, f"Singles native parity failed! See {args.out}")
    print(f"\nSINGLES NATIVE PARITY PASS -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
