"""Regulation M-D reference player qualification & frozen w256_10m_seed0 zero-shot evaluation.

Executes M-D Implementation Handoff Steps 2 & 3 on pinned Showdown fa76963:
1. M-C control replay (gen9championsvgc2026regmc on frozen aa6d5f0) verifying 0.00e+00 parity
   between ShowdownChannelSession and pikapro 0.2.0 ChannelSession.
2. Mirrored 96-game zero-shot development evaluation of unchanged w256_10m_seed0
   (cluster_artifacts/w256_10m_seed0/final.pt, release multinomial sampling law) on
   gen9championsvgc2026regmd across:
   - 12 training-disjoint Carryover M-C families (48 games: 24 CTS + 24 OTS, mirrored sides)
   - 12 Regulation M-D Newcomer families (48 games: 24 CTS + 24 OTS, mirrored sides)
   against an independent actor-only M-D legal heuristic opponent (MDJointHeuristic).
3. Exports playable Showdown HTML replays (M-C control, M-D CTS newcomer, M-D OTS newcomer,
   and sample cohort battles) + JSON report with family-clustered 95% bootstrap CIs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
import copy
import hashlib
import html as html_lib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay.common import require, showdown_engine_root, strict_json  # noqa: E402
from src.doubles.selfplay.md_channel_session import (  # noqa: E402
    SLOT_SIZE,
    ShowdownChannelSession,
    champions_vgc_action_table,
    champions_vgc_columns,
    load_champions_dex,
    open_channel_session,
    to_id,
)
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.replay_html import SHOWDOWN_REPLAY_HTML  # noqa: E402
from src.doubles.selfplay.slot_v2_search import SearchBridge  # noqa: E402


DEFAULT_CKPT = ROOT / "cluster_artifacts/w256_10m_seed0/final.pt"
DEFAULT_POOL = ROOT / "data/reg_md/md_dev_pool_v1.json"
MD_FORMAT = "gen9championsvgc2026regmd"
MC_FORMAT = "gen9championsvgc2026regmc"

# Full Gen 9 type chart: attacking_type -> {defending_type: multiplier}
TYPE_CHART: dict[str, dict[str, float]] = {
    "normal": {"rock": 0.5, "ghost": 0.0, "steel": 0.5},
    "fire": {"fire": 0.5, "water": 0.5, "grass": 2.0, "ice": 2.0, "bug": 2.0, "rock": 0.5, "dragon": 0.5, "steel": 2.0},
    "water": {"fire": 2.0, "water": 0.5, "grass": 0.5, "ground": 2.0, "rock": 2.0, "dragon": 0.5},
    "electric": {"water": 2.0, "electric": 0.5, "grass": 0.5, "ground": 0.0, "flying": 2.0, "dragon": 0.5},
    "grass": {"fire": 0.5, "water": 2.0, "grass": 0.5, "poison": 0.5, "ground": 2.0, "flying": 0.5, "bug": 0.5, "rock": 2.0, "dragon": 0.5, "steel": 0.5},
    "ice": {"fire": 0.5, "water": 0.5, "grass": 2.0, "ice": 0.5, "ground": 2.0, "flying": 2.0, "dragon": 2.0, "steel": 0.5},
    "fighting": {"normal": 2.0, "ice": 2.0, "poison": 0.5, "flying": 0.5, "psychic": 0.5, "bug": 0.5, "rock": 2.0, "ghost": 0.0, "dark": 2.0, "steel": 2.0, "fairy": 0.5},
    "poison": {"grass": 2.0, "poison": 0.5, "ground": 0.5, "rock": 0.5, "ghost": 0.5, "steel": 0.0, "fairy": 2.0},
    "ground": {"fire": 2.0, "electric": 2.0, "grass": 0.5, "poison": 2.0, "flying": 0.0, "bug": 0.5, "rock": 2.0, "steel": 2.0},
    "flying": {"electric": 0.5, "grass": 2.0, "fighting": 2.0, "bug": 2.0, "rock": 0.5, "steel": 0.5},
    "psychic": {"fighting": 2.0, "poison": 2.0, "psychic": 0.5, "dark": 0.0, "steel": 0.5},
    "bug": {"fire": 0.5, "grass": 2.0, "fighting": 0.5, "poison": 0.5, "flying": 0.5, "psychic": 2.0, "ghost": 0.5, "dark": 2.0, "steel": 0.5, "fairy": 0.5},
    "rock": {"fire": 2.0, "ice": 2.0, "fighting": 0.5, "ground": 0.5, "flying": 2.0, "bug": 2.0, "steel": 0.5},
    "ghost": {"normal": 0.0, "psychic": 2.0, "ghost": 2.0, "dark": 0.5},
    "dragon": {"dragon": 2.0, "steel": 0.5, "fairy": 0.0},
    "dark": {"fighting": 0.5, "psychic": 2.0, "ghost": 2.0, "dark": 0.5, "fairy": 0.5},
    "steel": {"fire": 0.5, "water": 0.5, "electric": 0.5, "ice": 2.0, "rock": 2.0, "steel": 0.5, "fairy": 2.0},
    "fairy": {"fire": 0.5, "fighting": 2.0, "poison": 0.5, "dragon": 2.0, "dark": 2.0, "steel": 0.5},
}


def _type_eff(atk_type: str, def_types: list[str], def_ability: str = "") -> float:
    at = atk_type.lower()
    ab = to_id(def_ability)
    if at == "ground" and ab == "levitate":
        return 0.0
    if at == "water" and ab in ("waterabsorb", "stormdrain", "dryskin"):
        return 0.0
    if at == "electric" and ab in ("voltabsorb", "lightningrod", "motordrive"):
        return 0.0
    if at == "fire" and ab == "flashfire":
        return 0.0
    if at == "grass" and ab == "sapsipper":
        return 0.0
    chart = TYPE_CHART.get(at, {})
    mult = 1.0
    for dt in def_types:
        mult *= chart.get(dt.lower(), 1.0)
    return mult


class MDJointHeuristic:
    """Independent actor-only M-D heuristic operating strictly on its own ShowdownChannelSession."""

    version = "md-actor-joint-heuristic-v1"

    def __init__(self, dex: dict[str, Any]):
        self.dex = dex

    def choose_command(
        self,
        session: ShowdownChannelSession,
        req: dict[str, Any],
        commands: list[str],
    ) -> str:
        me = session.side or "p1"
        foe = "p2" if me == "p1" else "p1"
        own_mons = (req.get("side") or {}).get("pokemon") or []
        foe_pub = session._public_mons[foe]

        # Preview phase: score each legal 4-mon order by offensive coverage vs foe's 6 previewed mons
        if req.get("teamPreview"):
            foe_types = [
                (self.dex["species"].get(fm.species_id) or {}).get("types", ["Normal"])
                for fm in foe_pub[:6]
            ]
            mon_scores = []
            for p in own_mons[:6]:
                sp_id = to_id((p.get("details") or "").split(",")[0])
                sp_types = (self.dex["species"].get(sp_id) or {}).get("types", ["Normal"])
                moves = [to_id(m) for m in (p.get("moves") or [])[:4]]
                cov = 0.0
                for ft in foe_types:
                    best = 0.5
                    for m in moves:
                        md = self.dex["moves"].get(m) or {}
                        if md.get("basePower", 0) > 0:
                            eff = _type_eff(md.get("type", "Normal"), ft)
                            stab = 1.5 if md.get("type") in sp_types else 1.0
                            best = max(best, eff * stab * (md.get("basePower", 60) / 80.0))
                    cov += best
                mon_scores.append(cov)

            best_cmd = commands[0]
            best_score = -1e9
            for cmd in commands:
                body = cmd[len("/choose "):].strip() if cmd.startswith("/choose ") else cmd.strip()
                digits = [int(ch) - 1 for ch in body[5:].strip() if ch.isdigit()]
                sc = sum((4 - k) * mon_scores[idx] for k, idx in enumerate(digits[:4]) if idx < len(mon_scores))
                if sc > best_score:
                    best_score = sc
                    best_cmd = cmd
            return best_cmd

        # Active battle / forced switch: score each legal joint command strictly from visible state
        active_reqs = req.get("active") or []
        foe_slots = []
        for s_i in range(2):
            av = session._active_slots[foe][s_i]
            if av.row is not None and av.hp > 0 and av.row < len(foe_pub):
                fm = foe_pub[av.row]
                if not fm.fainted:
                    sp = self.dex["species"].get(fm.species_id) or {}
                    foe_slots.append((s_i, fm, sp.get("types", ["Normal"]), fm.ability_id))
        foe_by_slot = {s_i: (fm, ft, fab) for s_i, fm, ft, fab in foe_slots}

        def _score_slot(slot_i: int, part: str) -> float:
            toks = part.split()
            if not toks or toks[0] == "pass":
                return 0.0
            if toks[0] == "switch":
                pos = int(toks[1]) - 1
                if not (0 <= pos < len(own_mons)):
                    return -50.0
                p = own_mons[pos]
                cond = (p.get("condition") or "0 fnt").split()[0]
                if "/" in cond:
                    a, b = cond.split("/", 1)
                    hp_f = int(a) / max(1, int(b))
                else:
                    hp_f = 0.0
                sp_id = to_id((p.get("details") or "").split(",")[0])
                sp_types = (self.dex["species"].get(sp_id) or {}).get("types", ["Normal"])
                def_pen = 0.0
                for _, _, ft, _ in foe_slots:
                    for t in ft:
                        def_pen += _type_eff(t, sp_types, p.get("ability", ""))
                # Voluntary switch tempo cost unless forced switch
                tempo = 0.0 if req.get("forceSwitch") else -35.0
                return tempo + 20.0 * hp_f - 4.0 * def_pen

            if toks[0] == "move":
                m_idx = int(toks[1]) - 1
                mega = "mega" in toks[2:]
                t_tok = next((t for t in toks[2:] if t in ("1", "+1", "2", "+2", "-1", "-2")), None)
                act = active_reqs[slot_i] if slot_i < len(active_reqs) else None
                if not act or slot_i >= len(own_mons):
                    return -100.0
                moves = act.get("moves") or []
                if not (0 <= m_idx < len(moves)):
                    return -100.0
                mv = moves[m_idx]
                mid = to_id(mv.get("id", ""))
                mdata = self.dex["moves"].get(mid) or {}
                own_p = own_mons[slot_i]
                sp_id = to_id((own_p.get("details") or "").split(",")[0])
                sp_types = (self.dex["species"].get(sp_id) or {}).get("types", ["Normal"])
                cat = mdata.get("category", "Status")
                bp = float(mdata.get("basePower", 0))
                if mid == "eruption" or mid == "dragonenergy" or mid == "waterspout":
                    cond = (own_p.get("condition") or "100/100").split()[0]
                    if "/" in cond:
                        a, b = cond.split("/", 1)
                        bp = 150.0 * (int(a) / max(1, int(b)))
                acc = 1.0 if mdata.get("accuracy") is True else float(mdata.get("accuracy", 100)) / 100.0
                bonus = 18.0 if mega else 0.0

                if cat == "Status":
                    if mid in ("protect", "detect", "kingsshield", "spikyshield"):
                        return bonus + 12.0
                    if mid == "tailwind" and not session._side_conds[me].get("tailwind"):
                        return bonus + 55.0
                    if mid == "trickroom" and "trick_room" not in session._pseudo:
                        return bonus + 50.0
                    if mid in ("helpinghand", "wideguard", "quickguard", "followme", "ragepowder"):
                        return bonus + 28.0
                    if mid in ("nastyplot", "swordsdance", "bulkup", "calmmind", "irondefense", "conversion"):
                        return bonus + 32.0
                    if mid in ("recover", "slackoff", "roost", "lunarblessing"):
                        cond = (own_p.get("condition") or "100/100").split()[0]
                        if "/" in cond:
                            a, b = cond.split("/", 1)
                            hp_f = int(a) / max(1, int(b))
                            return bonus + (60.0 if hp_f < 0.55 else 5.0)
                    return bonus + 15.0

                stab = 1.5 if mdata.get("type") in sp_types else 1.0
                stats = own_p.get("stats") or {}
                off_stat = float(stats.get("atk" if cat == "Physical" else "spa", 100)) / 120.0
                if mid == "fakeout" and session.turn <= 1:
                    bonus += 25.0
                if mid in ("icywind", "electroweb", "snarl", "muddywater", "rockslide"):
                    bonus += 10.0

                m_tgt = mv.get("target") or mdata.get("target", "normal")
                if t_tok in ("-1", "-2"):
                    # Do not attack own partner with damaging moves
                    return bonus - 80.0
                if t_tok in ("1", "+1", "2", "+2"):
                    f_slot = 0 if t_tok in ("1", "+1") else 1
                    info = foe_by_slot.get(f_slot)
                    if not info:
                        return bonus - 40.0
                    _, ft, fab = info
                    eff = _type_eff(mdata.get("type", "Normal"), ft, fab)
                    return bonus + bp * stab * eff * acc * off_stat
                if m_tgt in ("allAdjacentFoes", "allAdjacent"):
                    spread = 0.75 if len(foe_slots) > 1 else 1.0
                    dmg = sum(
                        bp * stab * _type_eff(mdata.get("type", "Normal"), ft, fab) * acc * off_stat * spread
                        for _, _, ft, fab in foe_slots
                    )
                    if m_tgt == "allAdjacent" and len(own_mons) > 1:
                        ally_i = 1 - slot_i
                        if ally_i < len(own_mons):
                            ally_p = own_mons[ally_i]
                            ally_sp = to_id((ally_p.get("details") or "").split(",")[0])
                            ally_types = (self.dex["species"].get(ally_sp) or {}).get("types", ["Normal"])
                            ally_eff = _type_eff(mdata.get("type", "Normal"), ally_types, ally_p.get("ability", ""))
                            dmg -= 0.75 * bp * stab * ally_eff * acc * off_stat * 0.85
                    return bonus + dmg
                # Default single/random foe target
                avg_eff = (
                    sum(_type_eff(mdata.get("type", "Normal"), ft, fab) for _, _, ft, fab in foe_slots)
                    / max(1, len(foe_slots))
                )
                return bonus + bp * stab * avg_eff * acc * off_stat
            return -50.0

        best_cmd = commands[0]
        best_score = -1e9
        for cmd in commands:
            body = cmd[len("/choose "):].strip() if cmd.startswith("/choose ") else cmd.strip()
            parts = [p.strip() for p in body.split(",")]
            sc = sum(_score_slot(i, p) for i, p in enumerate(parts[:2]))
            if sc > best_score:
                best_score = sc
                best_cmd = cmd
        return best_cmd


def _family_bootstrap_ci(scores: list[float], family_keys: list[str], *, seed: int = 20261202, draws: int = 10000) -> dict[str, float]:
    by_fam: dict[str, list[float]] = defaultdict(list)
    for y, f in zip(scores, family_keys, strict=True):
        by_fam[f].append(float(y))
    fams = sorted(by_fam)
    means = np.array([np.mean(by_fam[f]) for f in fams], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(means), size=(draws, len(means)))
    boot = means[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n_games": len(scores),
        "n_families": len(fams),
        "win_rate": float(np.mean(scores)) if scores else 0.0,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def _model_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        h.update(k.encode("utf-8"))
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _write_replay_html(out_path: Path, title: str, log_text: str, subtitle: str = "") -> None:
    safe_log = log_text.replace("</script>", "<\\/script>")
    content = SHOWDOWN_REPLAY_HTML.format(
        title=html_lib.escape(title),
        subtitle=html_lib.escape(subtitle or "Frozen w256_10m_seed0 · ShowdownChannelSession"),
        log=safe_log,
    ).replace('href="index.html"', 'href="../index.html"')
    out_path.write_text(content, encoding="utf-8")


def _play_one_game(
    bridge: SearchBridge,
    game_id: str,
    format_id: str,
    sheet_mode: str,
    team_p1: dict[str, Any],
    team_p2: dict[str, Any],
    learner_side: int,
    rng_seed: list[int],
    policy_seed: int,
    model: NativeSlotPolicyV2,
    layout: SlotObservation,
    device: str,
    opponent: MDJointHeuristic | Callable[[ShowdownChannelSession, dict, list[str], dict], str],
    *,
    verify_pikapro_mc: bool = False,
    observe_step: Callable[[list[dict], list[dict | None], dict], None] | None = None,
    observe_decision: Callable | None = None,
) -> dict[str, Any]:
    views = bridge.call({
        "op": "reset",
        "id": game_id,
        "config": {
            "format_id": format_id,
            "teams": [team_p1["runtime_team"], team_p2["runtime_team"]],
            "seed": rng_seed,
            "information_mode": sheet_mode,
        },
    })["views"]

    cursors = [0, 0]
    channels: list[ShowdownChannelSession | None] = [None, None]
    pk_channel = None
    pk_parity_checked = 0
    pk_max_logit_diff = 0.0
    if verify_pikapro_mc:
        from src.doubles.selfplay.pikapro_env import load_pikapro

        load_pikapro()

    gen = torch.Generator(device=device).manual_seed(policy_seed)
    decisions = 0
    rejections = 0
    unknown_names_total = 0
    cts_privacy_verified = True
    decision_ms: list[float] = []
    cols = champions_vgc_columns()
    foe_move_known_idx = [cols.index(f"foe{fi}.move{mi}_known") for fi in range(6) for mi in range(4)]

    for _step in range(180):
        if all(v["request"]["phase"] == "terminal" for v in views):
            break
        choices: list[dict[str, Any] | None] = [None, None]
        for side in (0, 1):
            req_view = views[side]["request"]
            if not req_view["requires_action"]:
                continue
            pkt = bridge.call({"op": "player_channel", "id": game_id, "side": side, "cursor": cursors[side]})
            if channels[side] is None:
                channels[side] = open_channel_session(
                    format_id, masks="joint", username=f"p{side + 1}", team=pkt["own_team"]
                )
                if verify_pikapro_mc and side == learner_side:
                    from pikapro.rl import ChannelSession

                    pk_channel = ChannelSession(
                        format_id, masks="joint", username=f"p{side + 1}", team=pkt["own_team"]
                    )
                    # Revert 1.3.0 acc changes in-memory ONLY for the frozen aa6d5f0 M-C control check
                    channels[side].dex = copy.deepcopy(channels[side].dex)
                    for mid, acc in {"rockslide": 90, "screech": 85, "steelwing": 90, "metalsound": 85, "frostbreath": 90}.items():
                        if mid in channels[side].dex["moves"]:
                            channels[side].dex["moves"][mid]["accuracy"] = acc

            ch = channels[side]
            assert ch is not None
            if pkt["lines"]:
                ch.feed_many(pkt["lines"])
                if pk_channel is not None and side == learner_side:
                    pk_channel.feed_many(pkt["lines"])
            cursors[side] = pkt["next_cursor"]
            req_line = "|request|" + json.dumps(pkt["request"], separators=(",", ":"))
            ch.feed(req_line)
            if pk_channel is not None and side == learner_side:
                pk_channel.feed(req_line)

            require(
                ch.needs_action and ch.error is None and ch.unknown_names == 0,
                f"Channel parse error in {game_id} side={side}: err={ch.error} unknown={ch.unknown_names}",
            )
            unknown_names_total += ch.unknown_names
            commands = pkt["commands"]

            if side == learner_side:
                t0 = time.perf_counter()
                obs = model.layout.encode_channel(ch)
                mask = ch.mask.copy()
                # Check CTS privacy at team preview (no foe moves known on CTS)
                if sheet_mode == "cts" and req_view["phase"] == "preview":
                    if any(ch.obs[idx] > 0.0 for idx in foe_move_known_idx):
                        cts_privacy_verified = False

                indexed = {ch.encode_command(cmd): cmd for cmd in commands}
                require(len(indexed) == len(commands), f"Command index collision in {game_id}")
                common = np.zeros_like(mask)
                common[list(indexed)] = mask[list(indexed)]
                require(bool(common.any()), f"Disjoint legal mask in {game_id}")

                with torch.inference_mode():
                    logs, val = model(
                        torch.as_tensor(obs[None, :], device=device),
                        torch.as_tensor(common[None, :], device=device),
                    )
                    if pk_channel is not None:
                        pk_mask = pk_channel.mask.copy()
                        pk_status = None
                        if model.layout.status_version:
                            pk_status = ch.public_status.encode(pk_channel.view, ch.side, ch.status_menu, pk_mask)
                        pk_obs = model.layout.encode(pk_channel.obs, pk_channel.view, pk_status)
                        require(np.allclose(obs, pk_obs, atol=1e-6), f"M-C control obs diff in {game_id}")
                        require(np.array_equal(mask, pk_mask), f"M-C control mask diff in {game_id}")
                        pk_logs, _ = model(
                            torch.as_tensor(pk_obs[None, :], device=device),
                            torch.as_tensor(common[None, :], device=device),
                        )
                        pk_max_logit_diff = max(
                            pk_max_logit_diff, float(torch.abs(logs[0, common] - pk_logs[0, common]).max())
                        )
                        pk_parity_checked += 1

                    act = int(torch.multinomial(logs[0].exp(), 1, generator=gen))
                if observe_decision is not None and req_view["phase"] == "move":
                    observe_decision(ch, req_view, list(indexed), logs[0].exp().cpu().numpy(), act)
                cmd_text = ch.choice(act)
                if pk_channel is not None:
                    pk_cmd = pk_channel.choice(act)
                    require(pk_cmd == cmd_text, f"M-C control choice diff: {pk_cmd!r} != {cmd_text!r}")
                require(
                    cmd_text == indexed[act] and cmd_text in commands,
                    f"Choice round-trip mismatch in {game_id}: {cmd_text!r}",
                )
                decision_ms.append((time.perf_counter() - t0) * 1000.0)
                decisions += 1
            else:
                if callable(opponent):
                    cmd_text = opponent(ch, pkt["request"], commands, views[side])
                else:
                    cmd_text = opponent.choose_command(ch, pkt["request"], commands)
                # Keep opponent session state synced by committing the action
                opp_act = ch.encode_command(cmd_text)
                if ch.mask[opp_act]:
                    ch.choice(opp_act)

            k = commands.index(cmd_text)
            if req_view["phase"] == "preview":
                choices[side] = {"decision_id": req_view["decision_id"], "order": req_view["preview_orders"][k]}
            else:
                choices[side] = {"decision_id": req_view["decision_id"], "codes": req_view["legal_pairs"][k]}

        step = bridge.call({"op": "step", "id": game_id, "choices": choices})
        if observe_step is not None:
            observe_step(views, choices, step)
        if not step["accepted"]:
            rejections += 1
        views = step["views"]
        if all(v["request"]["phase"] == "terminal" for v in views):
            rewards = step["rewards"]
            full_log = bridge.call({"op": "full_log", "id": game_id}).get("log", "")
            bridge.call({"op": "close", "id": game_id})
            r_me = float(rewards[learner_side])
            score = 1.0 if r_me > 0 else (0.0 if r_me < 0 else 0.5)
            turns_observed = max([ch.turn for ch in channels if ch is not None] + [0])
            for ln in full_log.splitlines():
                if ln.startswith("|turn|"):
                    tok = ln.split("|")[2]
                    if tok.isdigit():
                        turns_observed = max(turns_observed, int(tok))
            return {
                "game_id": game_id,
                "format_id": format_id,
                "sheet_mode": sheet_mode,
                "learner_side": learner_side,
                "team_p1": team_p1["team_id"],
                "team_p2": team_p2["team_id"],
                "terminal": True,
                "score": score,
                "winner": "learner" if score == 1.0 else ("opponent" if score == 0.0 else "draw"),
                "turns": turns_observed,
                "decisions": decisions,
                "rejections": rejections,
                "unknown_names": unknown_names_total,
                "cts_privacy_verified": cts_privacy_verified,
                "decision_ms": decision_ms,
                "pk_parity_checked": pk_parity_checked,
                "pk_max_logit_diff": pk_max_logit_diff,
                "log": full_log,
            }

    bridge.call({"op": "close", "id": game_id})
    return {
        "game_id": game_id,
        "format_id": format_id,
        "sheet_mode": sheet_mode,
        "learner_side": learner_side,
        "terminal": False,
        "score": 0.0,
        "winner": "timeout",
        "turns": 180,
        "decisions": decisions,
        "rejections": rejections,
        "unknown_names": unknown_names_total,
        "cts_privacy_verified": cts_privacy_verified,
        "decision_ms": decision_ms,
        "log": "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "tmp/md-zero-shot-w256-01")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mc-control-manifest", type=Path, default=None,
                        help="Optional frozen M-C (aa6d5f0) build manifest; replays one M-C control game "
                             "with pikapro logit parity. Skipped when omitted.")
    args = parser.parse_args()

    started = time.perf_counter()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    pool_data = json.loads(args.pool.read_text(encoding="utf-8"))
    teams = pool_data["teams"]
    carryover = [t for t in teams if t["cohort"] == "carryover"]
    newcomer = [t for t in teams if t["cohort"] == "newcomer"]
    require(len(carryover) == 12 and len(newcomer) == 12, "Expected 12 carryover + 12 newcomer teams")

    layout = SlotObservation.from_columns(champions_vgc_columns())
    loaded = torch.load(args.ckpt, weights_only=True, map_location="cpu")
    cfg = loaded["config"]
    layout = layout.configured(cfg)
    model = NativeSlotPolicyV2(
        layout,
        champions_vgc_action_table(),
        SLOT_SIZE,
        width=int(cfg["width"]),
        cond_dim=int(cfg["cond_dim"]),
    ).to(device).eval()
    model.load_state_dict(loaded["model"], strict=True)
    model_hash = _model_sha256(model)

    dex = load_champions_dex()
    opponent = MDJointHeuristic(dex)

    out_dir = args.out
    replays_dir = out_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    # 1. Optional M-C control replay on frozen aa6d5f0 verifying 0.00e+00 parity with pikapro 0.2.0
    mc_ctrl = None
    if args.mc_control_manifest is not None:
        mc_manifest = strict_json(args.mc_control_manifest)
        mc_engine = Path(mc_manifest["engine_root"])
        if not mc_engine.is_absolute():
            mc_engine = (ROOT / mc_engine).resolve()
        mc_bridge = SearchBridge(mc_engine)
        try:
            mc_ctrl = _play_one_game(
                mc_bridge,
                "mc_control_ots_01",
                MC_FORMAT,
                "ots",
                carryover[0],
                carryover[1],
                learner_side=0,
                rng_seed=[2026, 12, 2, 1],
                policy_seed=90001,
                model=model,
                layout=layout,
                device=device,
                opponent=opponent,
                verify_pikapro_mc=True,
            )
        finally:
            mc_bridge.close()
        _write_replay_html(
            replays_dir / "mc_control_ots.html",
            "M-C Control (aa6d5f0) — w256_10m_seed0 vs MDJointHeuristic (OTS)",
            mc_ctrl["log"],
        )
        print(
            f"[M-C control] winner={mc_ctrl['winner']} turns={mc_ctrl['turns']} "
            f"parity_decisions={mc_ctrl['pk_parity_checked']} max_logit_diff={mc_ctrl['pk_max_logit_diff']:.2e}",
            flush=True,
        )

    # 2. Mirrored 96-game M-D Zero-Shot Evaluation on Showdown fa76963
    schedule: list[dict[str, Any]] = []
    # Carryover cohort (12 families x 2 sheets x 2 mirrored sides = 48 games)
    for i in range(12):
        opp_team = carryover[(i + 5) % 12]
        for sheet in ("cts", "ots"):
            for side in (0, 1):
                schedule.append({
                    "cohort": "carryover",
                    "family_id": carryover[i]["family_id"],
                    "learner_team": carryover[i],
                    "opponent_team": opp_team,
                    "sheet_mode": sheet,
                    "learner_side": side,
                    "seed": [4001 + i, 100 + (0 if sheet == "cts" else 1), 10 + side, 77],
                    "policy_seed": 10000 + i * 10 + (0 if sheet == "cts" else 2) + side,
                })
    # Newcomer cohort (12 families x 2 sheets x 2 mirrored sides = 48 games)
    for i in range(12):
        opp_team = newcomer[(i + 5) % 12]
        for sheet in ("cts", "ots"):
            for side in (0, 1):
                schedule.append({
                    "cohort": "newcomer",
                    "family_id": newcomer[i]["family_id"],
                    "learner_team": newcomer[i],
                    "opponent_team": opp_team,
                    "sheet_mode": sheet,
                    "learner_side": side,
                    "seed": [5001 + i, 200 + (0 if sheet == "cts" else 1), 10 + side, 88],
                    "policy_seed": 20000 + i * 10 + (0 if sheet == "cts" else 2) + side,
                })

    results: list[dict[str, Any]] = []
    all_ms: list[float] = []
    saved_replays: list[dict[str, str]] = []
    if mc_ctrl is not None:
        saved_replays.append({
            "file": "replays/mc_control_ots.html",
            "label": "M-C Control (aa6d5f0, OTS)",
            "summary": f"{mc_ctrl['winner']} in {mc_ctrl['turns']}t (parity {mc_ctrl['pk_parity_checked']} dec, diff={mc_ctrl['pk_max_logit_diff']:.2e})",
        })

    md_bridge = SearchBridge(showdown_engine_root())
    try:
        for idx, row in enumerate(schedule):
            t_p1 = row["learner_team"] if row["learner_side"] == 0 else row["opponent_team"]
            t_p2 = row["opponent_team"] if row["learner_side"] == 0 else row["learner_team"]
            gid = f"md_{row['cohort'][:4]}_{idx:03d}_{row['sheet_mode']}_s{row['learner_side']}"
            res = _play_one_game(
                md_bridge,
                gid,
                MD_FORMAT,
                row["sheet_mode"],
                t_p1,
                t_p2,
                learner_side=row["learner_side"],
                rng_seed=row["seed"],
                policy_seed=row["policy_seed"],
                model=model,
                layout=layout,
                device=device,
                opponent=opponent,
            )
            all_ms.extend(res["decision_ms"])
            # Save highlighted M-D replays (first CTS newcomer, first OTS newcomer, plus 2 more diverse archetypes)
            if idx in (48, 50, 56, 68, 72, 0):
                fname = f"{gid}.html"
                title = (
                    f"M-D {row['cohort'].title()} ({row['sheet_mode'].upper()}) — "
                    f"w256 ({row['learner_team']['team_id']}) vs Heuristic ({row['opponent_team']['team_id']})"
                )
                _write_replay_html(replays_dir / fname, title, res["log"])
                saved_replays.append({
                    "file": f"replays/{fname}",
                    "label": title,
                    "summary": f"{res['winner']} in {res['turns']}t ({res['decisions']} dec, {res['rejections']} rej)",
                })
            rec = {k: v for k, v in res.items() if k not in ("log", "decision_ms")}
            rec["cohort"] = row["cohort"]
            rec["family_id"] = row["family_id"]
            rec["learner_team"] = row["learner_team"]["team_id"]
            rec["opponent_team"] = row["opponent_team"]["team_id"]
            results.append(rec)
            if (idx + 1) % 24 == 0:
                wr = float(np.mean([r["score"] for r in results]))
                print(f"[{idx + 1}/{len(schedule)}] cumulative win_rate={wr:.2%} elapsed={time.perf_counter() - started:.1f}s", flush=True)
    finally:
        md_bridge.close()

    def _slice_stats(pred) -> dict[str, Any]:
        sub = [r for r in results if pred(r)]
        return _family_bootstrap_ci([r["score"] for r in sub], [r["family_id"] for r in sub])

    summary = {
        "overall": _slice_stats(lambda _r: True),
        "carryover": _slice_stats(lambda r: r["cohort"] == "carryover"),
        "newcomer": _slice_stats(lambda r: r["cohort"] == "newcomer"),
        "cts": _slice_stats(lambda r: r["sheet_mode"] == "cts"),
        "ots": _slice_stats(lambda r: r["sheet_mode"] == "ots"),
        "carryover_cts": _slice_stats(lambda r: r["cohort"] == "carryover" and r["sheet_mode"] == "cts"),
        "carryover_ots": _slice_stats(lambda r: r["cohort"] == "carryover" and r["sheet_mode"] == "ots"),
        "newcomer_cts": _slice_stats(lambda r: r["cohort"] == "newcomer" and r["sheet_mode"] == "cts"),
        "newcomer_ots": _slice_stats(lambda r: r["cohort"] == "newcomer" and r["sheet_mode"] == "ots"),
    }

    report = {
        "schema": "md-zero-shot-w256-eval-v1",
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "format_id": MD_FORMAT,
        "checkpoint": str(args.ckpt),
        "model_sha256": model_hash,
        "opponent": opponent.version,
        "sampling_law": "release_multinomial_temp_1.0",
        "device": device,
        "mc_control": None if mc_ctrl is None else {
            "format_id": MC_FORMAT,
            "winner": mc_ctrl["winner"],
            "turns": mc_ctrl["turns"],
            "parity_decisions": mc_ctrl["pk_parity_checked"],
            "max_logit_diff": mc_ctrl["pk_max_logit_diff"],
            "rejections": mc_ctrl["rejections"],
            "unknown_names": mc_ctrl["unknown_names"],
        },
        "technical": {
            "total_games": len(results),
            "terminal_games": sum(1 for r in results if r["terminal"]),
            "total_decisions": sum(r["decisions"] for r in results),
            "total_rejections": sum(r["rejections"] for r in results),
            "total_unknown_names": sum(r["unknown_names"] for r in results),
            "all_cts_privacy_verified": all(r["cts_privacy_verified"] for r in results),
            "decision_p50_ms": float(np.median(all_ms)) if all_ms else None,
            "decision_p95_ms": float(np.quantile(all_ms, 0.95)) if all_ms else None,
            "wall_seconds": round(time.perf_counter() - started, 2),
        },
        "summary": summary,
        "replays": saved_replays,
        "games": results,
    }
    write_json(out_dir / "report.json", report)

    # Render clean summary HTML dashboard linking all playable replays
    rows_html = []
    for key, label in (
        ("overall", "Overall M-D (96 games, 24 families)"),
        ("carryover", "Carryover M-C Families (48 games, 12 families)"),
        ("newcomer", "Newcomer M-D Families (48 games, 12 families)"),
        ("cts", "Closed Team Sheet — CTS (48 games)"),
        ("ots", "Open Team Sheet — OTS (48 games)"),
        ("carryover_cts", "Carryover · CTS (24 games)"),
        ("carryover_ots", "Carryover · OTS (24 games)"),
        ("newcomer_cts", "Newcomer · CTS (24 games)"),
        ("newcomer_ots", "Newcomer · OTS (24 games)"),
    ):
        s = summary[key]
        rows_html.append(
            f"<tr><td>{label}</td><td>{s['n_games']}</td><td>{s['n_families']}</td>"
            f"<td><b>{s['win_rate']:.2%}</b></td>"
            f"<td>{s['ci95_low']:.2%} – {s['ci95_high']:.2%}</td></tr>"
        )
    replay_links = "\n".join(
        f"<li><a href='{r['file']}'>{html_lib.escape(r['label'])}</a> — {html_lib.escape(r['summary'])}</li>"
        for r in saved_replays
    )
    index_html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>Regulation M-D Zero-Shot w256 Evaluation</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;background:#0f141e;color:#e6edf3}}
table{{width:100%;border-collapse:collapse;margin:1rem 0}}th,td{{padding:8px 10px;border-bottom:1px solid #2b3547;text-align:left}}
a{{color:#58a6ff}}code{{background:#1b2433;padding:2px 6px;border-radius:4px}}</style></head>
<body>
<h1>Regulation M-D Zero-Shot Evaluation — Frozen <code>w256_10m_seed0</code></h1>
<p>Showdown pin: <code>fa76963</code> · Format: <code>{MD_FORMAT}</code> · Opponent: <code>{opponent.version}</code> ·
Terminal: <b>{report['technical']['terminal_games']}/{report['technical']['total_games']}</b> ·
Rejections: <b>{report['technical']['total_rejections']}</b> ·
Unknown names: <b>{report['technical']['total_unknown_names']}</b> ·
CTS privacy verified: <b>{report['technical']['all_cts_privacy_verified']}</b> ·
Decision p95: <b>{report['technical']['decision_p95_ms']:.2f} ms</b></p>
<table><thead><tr><th>Cohort / Sheet</th><th>Games</th><th>Families</th><th>Win Rate</th><th>Family 95% CI</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>
<h2>Playable Showdown HTML Replays</h2>
<ul>{replay_links}</ul>
</body></html>"""
    (out_dir / "index.html").write_text(index_html, encoding="utf-8")

    print("\n=== M-D ZERO-SHOT w256_10m_seed0 SUMMARY ===")
    for k in ("overall", "carryover", "newcomer", "cts", "ots", "carryover_cts", "carryover_ots", "newcomer_cts", "newcomer_ots"):
        s = summary[k]
        print(f"  {k:15s}: {s['win_rate']:6.2%} (95% CI {s['ci95_low']:6.2%} - {s['ci95_high']:6.2%}, n={s['n_games']}, fams={s['n_families']})")
    print(f"  Technical: terminal={report['technical']['terminal_games']}/{report['technical']['total_games']}, "
          f"rejections={report['technical']['total_rejections']}, unknown_names={report['technical']['total_unknown_names']}, "
          f"cts_privacy={report['technical']['all_cts_privacy_verified']}, p95={report['technical']['decision_p95_ms']:.2f}ms, "
          f"wall={report['technical']['wall_seconds']}s")
    print(f"  Report: {out_dir / 'report.json'}")
    print(f"  Dashboard: {out_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
