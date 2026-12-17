"""Ranked Singles recommendations for the live Switch advisor (read-only).

Mirrors ``SwitchPolicyAdvisor.recommend`` (Doubles) for Singles: the state machine's board is written as
Showdown protocol lines for a pikapro ``ChannelSession`` in the Singles format (p1a / p2a only, bring 3),
then the frozen native Singles policy (``NativeSinglesPolicyV1``, default the tranche-4 reference model)
scores every legal action. The payload has the Doubles keys plus ``format: "singles"``.

Slot convention (Switch plate positions): your active is own slot 0, the opponent's is opp slot 1.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config.regulation import REGULATION
from src.cv_bridge.switch_live_advisor import (
    DEFAULT_DEX_PATH,
    OwnMonSpec,
    is_mega_form_of,
    own_enditem_line,
    own_request_item,
    side_condition_lines,
    to_id,
)

ROOT = Path(__file__).resolve().parents[2]
FORMAT = REGULATION.singles_format
DEFAULT_SINGLES_CHECKPOINT = ROOT / "build/singles_tranche4_8m_seed0/final.pt"
PROTECT_STALL_MOVES = frozenset({"protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
                                 "silktrap", "burningbulwark", "obstruct", "endure"})
USERNAME = "CalmMindVGC"


def default_singles_team_path() -> Path:
    return ROOT / "teams" / f"{REGULATION.slug}_singles_team.txt"


class SwitchSinglesPolicyAdvisor:
    """Native pikapro + frozen Singles policy, Top-K recommendations from the Singles board."""

    def __init__(self, checkpoint_path: Path = DEFAULT_SINGLES_CHECKPOINT, dex_path: Path = DEFAULT_DEX_PATH,
                 device: str = "cpu"):
        from src.doubles.selfplay.pikapro_env import load_pikapro
        from src.singles.selfplay.native_singles_showdown import load_native_singles_checkpoint

        self._pk = load_pikapro()
        self.pikapro_version = str(getattr(self._pk, "__version__", "0.3.0"))
        self.checkpoint_path = Path(checkpoint_path)
        self.dex = json.loads(Path(dex_path).read_text(encoding="utf-8"))
        self.device = device
        self.model, self.layout, self.slot_size, self.info = load_native_singles_checkpoint(
            self.checkpoint_path, FORMAT, device=device)
        self.model.eval()
        self._space = self._pk.ActionSpace(FORMAT)
        self.preview_mode = str(self.info.get("preview_mode", "learned"))
        self.checkpoint_file_sha256 = self.info.get("checkpoint_sha256") or hashlib.sha256(
            self.checkpoint_path.read_bytes()).hexdigest()
        self.model_param_sha256 = self.info.get("model_sha256")
        self.label = f"{self.checkpoint_path.parent.name} ({str(self.model_param_sha256 or '')[:8]})"

    # ------------------------------------------------------------------ helpers
    def _name(self, sp: str) -> str:
        return str(self.dex["species"].get(sp, {}).get("name") or sp.title())

    def _side_poke(self, mem: Any, m: OwnMonSpec, *, active: bool, fainted: bool) -> dict[str, Any]:
        cur, mx = mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))
        return {
            "ident": f"p1: {m.species}", "details": m.details,
            "condition": "0 fnt" if fainted else f"{cur}/{mx}", "active": active, "stats": m.stats,
            "moves": m.move_ids, "baseAbility": m.ability_id, "item": own_request_item(mem, m),
            "ability": m.ability_id,
        }

    def _is_fainted(self, mem: Any, m: OwnMonSpec) -> bool:
        return mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))[0] <= 0 or m.species_id in mem.own_fainted

    def _human(self, cmd: str, phase: str, own_specs: list[OwnMonSpec], brought: list[OwnMonSpec],
               active: OwnMonSpec | None) -> str:
        toks = cmd.split()
        if not toks:
            return cmd
        if toks[0] == "team":
            digits = [int(ch) - 1 for ch in "".join(toks[1:]) if ch.isdigit()]
            names = [own_specs[i].species for i in digits if 0 <= i < len(own_specs)]
            if names:
                back = ", ".join(names[1:3])
                return f"Lead: {names[0]}" + (f"  |  Back: {back}" if back else "")
            return cmd
        if toks[0] == "switch" and len(toks) >= 2 and toks[1].isdigit():
            idx = int(toks[1]) - 1
            # pikapro switch indices address the 6-Pokémon roster (team file order), not the brought three.
            target = own_specs[idx].species if 0 <= idx < len(own_specs) else f"#{idx + 1}"
            if phase == "FORCE_SWITCH" or active is None:
                return f"Switch in: {target}"
            return f"{active.species}: Switch → {target}"
        if toks[0] == "move" and len(toks) >= 2 and toks[1].isdigit() and active is not None:
            idx = int(toks[1]) - 1
            move = active.moves[idx] if 0 <= idx < len(active.moves) else f"Move {idx + 1}"
            mega = "[MEGA] " if any(t in ("mega", "megax", "megay") for t in toks[2:]) else ""
            return f"{active.species}: {mega}{move}"
        return f"{active.species}: {cmd}" if active is not None else cmd

    # ------------------------------------------------------------------ main entry
    def recommend(self, mem: Any, packed_team: str, phase: str, *, top_k: int = 3) -> dict[str, Any]:
        from pikapro.rl import ChannelSession

        from src.singles.selfplay.native_singles_showdown import apply_preview_mask_mode

        t0 = time.perf_counter()
        own_specs: list[OwnMonSpec] = list(mem.own_specs)
        enemy_valid = [sp for sp in mem.enemy_team if sp != "unknown"]
        if len(enemy_valid) < 2:
            return {"ok": False, "reason": "waiting_for_opponent_roster", "phase": phase, "format": "singles"}

        lines = [
            f"|player|p1|{USERNAME}||", "|player|p2|Opponent||", "|gametype|singles", "|gen|9",
            f"|tier|[Gen 9] Champions BSS Reg {REGULATION.display}", "|teamsize|p1|6",
            f"|teamsize|p2|{min(6, max(3, len(enemy_valid)))}", "|clearpoke",
        ]
        lines += [f"|poke|p1|{m.details}|" for m in own_specs]
        lines += [f"|poke|p2|{self._name(sp)}, L50|" for sp in enemy_valid[:6]]
        lines.append("|teampreview|3")

        brought: list[OwnMonSpec] = []
        active: OwnMonSpec | None = None
        if phase == "TEAM_PREVIEW":
            req: dict[str, Any] = {
                "teamPreview": True, "maxChosenTeamSize": 3,
                "side": {"name": USERNAME, "id": "p1", "pokemon": [
                    self._side_poke(mem, m, active=False, fainted=False) for m in own_specs]},
                "rqid": 1,
            }
        else:
            own_slot = mem.own_slots[0]
            own_id = own_slot.species_id if (own_slot.species_id in mem.own_by_id
                                             and (own_slot.has_occupant or phase == "FORCE_SWITCH")) else None
            if phase == "FORCE_SWITCH" and own_id is None:
                own_id = next((sp for sp in getattr(mem, "_pending_pivot_species", set()) if sp in mem.own_by_id),
                              None)
            opp_slot = mem.opp_slots[1]
            opp_id = opp_slot.species_id if (opp_slot.has_occupant and opp_slot.species_id in enemy_valid[:6]) else None
            if own_id is None or opp_id is None:
                return {"ok": False, "reason": "waiting_for_active_slots", "phase": phase, "format": "singles"}
            lines += ["|teamsize|p1|3", "|teamsize|p2|3", "|start"]

            brought_ids = [own_id]
            for sp in list(mem.own_brought) + [m.species_id for m in own_specs]:
                if len(brought_ids) >= 3:
                    break
                if sp not in brought_ids and sp in mem.own_by_id:
                    brought_ids.append(sp)
            brought = [mem.own_by_id[sp] for sp in brought_ids]
            active = brought[0]

            for m in brought[1:]:  # fainted bench first, so the side's fainted count is right
                if self._is_fainted(mem, m):
                    lines += [f"|switch|p1a: {m.species}|{m.details}|{m.max_hp}/{m.max_hp}", f"|faint|p1a: {m.species}"]
            cur, mx = mem.own_hp.get(active.species_id, (active.max_hp, active.max_hp))
            active_fainted = self._is_fainted(mem, active)
            if active_fainted:
                lines += [f"|switch|p1a: {active.species}|{active.details}|1/{mx}", f"|faint|p1a: {active.species}"]
            else:
                lines.append(f"|switch|p1a: {active.species}|{active.details}|{cur}/{mx}")
                if active.species_id in getattr(mem, "own_status", {}):
                    lines.append(f"|-status|p1a: {active.species}|{mem.own_status[active.species_id]}")
                end_line = own_enditem_line(mem, "p1a", active)
                if end_line:
                    lines.append(end_line)
                if is_mega_form_of(mem.own_mega_species, active.species_id, self.dex):
                    mega_name = self._name(mem.own_mega_species)
                    lines += [f"|detailschange|p1a: {active.species}|{mega_name}, L50|",
                              f"|-mega|p1a: {active.species}|{active.species}|{active.item}"]
                if changed := mem.own_type_changes.get(active.species_id):
                    lines.append(f"|-start|p1a: {active.species}|typechange|{changed.title()}")
                for st_k, st_v in sorted(mem.own_boosts.get(active.species_id, {}).items()):
                    if st_v:
                        lines.append(f"|-{'boost' if st_v > 0 else 'unboost'}|p1a: {active.species}|{st_k}|{abs(st_v)}")

            declared = enemy_valid[:6]
            def reveal_moves(sp: str) -> None:
                # Replay while this Pokémon occupies p2a so the channel assigns
                # the moves and spent PP to the right preview row.
                for mv in mem.opp_revealed_moves.get(sp, []):
                    uses = len(mem.opp_move_turns.get((sp, mv), ()))
                    lines.extend([f"|move|p2a: {self._name(sp)}|{mv}|p1a: {active.species}"] * max(1, uses))

            opp_fainted = [sp for sp in declared if sp in mem.opp_fainted and sp != opp_id][:2]
            for sp in opp_fainted:
                lines.append(f"|switch|p2a: {self._name(sp)}|{self._name(sp)}, L50|100/100")
                reveal_moves(sp)
                lines.append(f"|faint|p2a: {self._name(sp)}")
            room = max(0, 2 - len(opp_fainted))
            opp_bench = [sp for sp in getattr(mem, "opp_seen_in_battle", []) if sp in declared and sp != opp_id
                         and sp not in mem.opp_fainted][:room]
            for sp in opp_bench:
                pct = max(1, min(100, int(mem.opp_hp.get(sp, 100))))
                lines.append(f"|switch|p2a: {self._name(sp)}|{self._name(sp)}, L50|{pct}/100")
                reveal_moves(sp)
            opp_name = self._name(opp_id)
            pct = mem.opp_hp.get(opp_id, 100)
            if pct <= 0 or opp_id in mem.opp_fainted:
                lines.append(f"|switch|p2a: {opp_name}|{opp_name}, L50|1/100")
                reveal_moves(opp_id)
                lines.append(f"|faint|p2a: {opp_name}")
            else:
                lines.append(f"|switch|p2a: {opp_name}|{opp_name}, L50|{pct}/100")
                if opp_id in getattr(mem, "opp_status", {}):
                    lines.append(f"|-status|p2a: {opp_name}|{mem.opp_status[opp_id]}")
                if is_mega_form_of(mem.opp_mega_species, opp_id, self.dex):
                    lines += [f"|detailschange|p2a: {opp_name}|{self._name(mem.opp_mega_species)}, L50|",
                              f"|-mega|p2a: {opp_name}|{opp_name}|"]
                if changed := mem.opp_type_changes.get(opp_id):
                    lines.append(f"|-start|p2a: {opp_name}|typechange|{changed.title()}")
                if opp_id in mem.opp_revealed_ability:
                    lines.append(f"|-ability|p2a: {opp_name}|{mem.opp_revealed_ability[opp_id]}")
                if opp_id in mem.opp_revealed_item:
                    lines.append(f"|-item|p2a: {opp_name}|{mem.opp_revealed_item[opp_id]}")
                for st_k, st_v in sorted(mem.opp_boosts.get(opp_id, {}).items()):
                    if st_v:
                        lines.append(f"|-{'boost' if st_v > 0 else 'unboost'}|p2a: {opp_name}|{st_k}|{abs(st_v)}")
                reveal_moves(opp_id)

            if mem.weather:
                proto_w = "Snowscape" if mem.weather.lower() in ("snow", "hail", "snowscape") else mem.weather
                lines.append(f"|-weather|{proto_w}")
            if mem.terrain:
                lines.append(f"|-fieldstart|move: {mem.terrain}")
            if mem.trick_room:
                lines.append("|-fieldstart|move: Trick Room")
            lines.extend(side_condition_lines(mem, USERNAME))
            tinfo = getattr(mem, "own_trapped", {}).get(active.species_id)
            if tinfo and not active_fainted:
                mv_disp = str(tinfo.get("move_name") or tinfo.get("move") or "Whirlpool")
                lines.append(f"|-activate|p1a: {active.species}|move: {mv_disp}|[of] p2a: {opp_name}")
            lines.append(f"|turn|{max(1, mem.turn)}")

            side = [self._side_poke(mem, m, active=(i == 0), fainted=self._is_fainted(mem, m))
                    for i, m in enumerate(brought)]
            pivots = getattr(mem, "_pending_pivot_species", set())
            if phase == "FORCE_SWITCH" and not (active_fainted or active.species_id in pivots):
                phase = "TURN_DECISION"
            if phase == "FORCE_SWITCH":
                req = {"forceSwitch": [True], "side": {"name": USERNAME, "id": "p1", "pokemon": side},
                       "rqid": max(2, mem.turn + 1)}
            else:
                req = {"active": [self._active_request(mem, active)],
                       "side": {"name": USERNAME, "id": "p1", "pokemon": side}, "rqid": max(2, mem.turn + 1)}

        sess = ChannelSession(FORMAT, masks="joint", username=USERNAME, team=packed_team)
        sess.feed_many(lines)
        sess.feed("|request|" + json.dumps(req, separators=(",", ":")))
        if not sess.needs_action or sess.error:
            return {"ok": False, "reason": f"channel_error:{sess.error or 'no_action'}", "phase": phase,
                    "format": "singles", "latency_ms": round(1000.0 * (time.perf_counter() - t0), 2)}
        obs = self.layout.encode(np.asarray(sess.obs, dtype=np.float32), sess.view)
        raw_mask = np.asarray(sess.mask, dtype=bool)
        mask = apply_preview_mask_mode(raw_mask[None, :], self.slot_size, self.preview_mode)[0]
        if not mask.any():
            return {"ok": False, "reason": "empty_legal_mask", "phase": phase, "format": "singles"}
        with torch.inference_mode():
            logp, value = self.model(torch.as_tensor(obs[None, :], device=self.device),
                                     torch.as_tensor(mask[None, :], device=self.device))
        probs = logp[0].exp().cpu().numpy()
        probs = np.where(mask, probs, 0.0)
        probs = probs / max(float(probs.sum()), 1e-12)
        val = float(value.reshape(-1)[0].item())
        legal = np.flatnonzero(mask)
        ranked_all = legal[np.argsort(-probs[legal])]

        def protect_warnings(cmd: str) -> list[dict[str, Any]]:
            if phase != "TURN_DECISION" or active is None:
                return []
            streak = int((getattr(mem, "own_protect_streak", {}) or {}).get(active.species_id, 0))
            toks = cmd.split()
            if streak < 1 or len(toks) < 2 or toks[0] != "move" or not toks[1].isdigit():
                return []
            idx = int(toks[1]) - 1
            if not (0 <= idx < len(active.move_ids)) or active.move_ids[idx] not in PROTECT_STALL_MOVES:
                return []
            odds = round(100.0 / (3 ** streak), 1)
            move = active.moves[idx] if idx < len(active.moves) else active.move_ids[idx]
            return [{"slot": 0, "species": active.species, "move": move, "streak": streak, "attempt": streak + 1,
                     "success_pct": odds,
                     "text": f"Consecutive {move} (#{streak + 1}, ~{odds:.0f}% odds — policy cannot observe Protect streak)"}]

        def command(idx: int) -> str:
            # The session answers a request once, so name every candidate from the action space.
            return str(self._space.describe(int(idx)))

        def same_play(session_cmd: str, named_cmd: str) -> bool:
            if session_cmd == named_cmd:
                return True
            # A switch is numbered twice: the action name counts the 6-slot roster (team file order), the
            # session's choice counts the request's side (the brought three). Same play if both name one Pokémon.
            s, n = session_cmd.split(), named_cmd.split()
            if s[:1] != ["switch"] or n[:1] != ["switch"] or len(s) < 2 or len(n) < 2:
                return False
            if not (s[1].isdigit() and n[1].isdigit()):
                return False
            k, j = int(s[1]) - 1, int(n[1]) - 1
            return 0 <= k < len(brought) and 0 <= j < len(own_specs) and brought[k].species_id == own_specs[j].species_id

        if len(ranked_all):
            top_session = sess.choice(int(ranked_all[0]))
            top_session = top_session[len("/choose "):] if top_session.startswith("/choose ") else top_session
            if not same_play(top_session, command(int(ranked_all[0]))):
                return {"ok": False, "reason": f"action_naming_mismatch:{top_session}", "phase": phase,
                        "format": "singles"}

        def cand(idx: int) -> dict[str, Any]:
            cmd = command(idx)
            out: dict[str, Any] = {"command": cmd, "human": self._human(cmd, phase, own_specs, brought, active),
                                   "prob": round(float(probs[idx]), 4)}
            warns = protect_warnings(cmd)
            if warns:
                out["protect_warnings"] = warns
            return out

        if phase == "TEAM_PREVIEW":
            # The two back Pokémon's order changes nothing in battle: merge orders with the same lead and
            # the same pair behind it, keeping the likelier order's command.
            groups: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}
            for i in ranked_all:
                cmd = command(i)
                digits = [ch for ch in cmd.split(" ", 1)[-1] if ch.isdigit()]
                key = (digits[0] if digits else cmd, frozenset(digits[1:]))
                if key in groups:
                    groups[key]["prob"] = round(groups[key]["prob"] + float(probs[i]), 4)
                elif len(groups) < top_k:
                    groups[key] = cand(i)
            candidates = sorted(groups.values(), key=lambda c: -c["prob"])
        else:
            candidates = [cand(i) for i in ranked_all[:top_k]]
        non_protect = None
        if candidates and candidates[0].get("protect_warnings"):
            non_protect = next((cand(i) for i in ranked_all if not protect_warnings(command(i))), None)
        return {
            "ok": True, "format": "singles", "phase": phase, "turn": mem.turn, "battle_index": mem.battle_index,
            "decision_rev": getattr(mem, "decision_rev", 0), "choice_reason": getattr(mem, "choice_reason", phase),
            "pp_provenance": "default", "checkpoint_file_sha256": self.checkpoint_file_sha256,
            "model_param_sha256": self.model_param_sha256, "value": round(val, 4),
            "win_prob_pct": round(50.0 * (val + 1.0), 1), "legal_actions": int(mask.sum()),
            "candidates": candidates, "non_protect_alternative": non_protect,
            "top_command": candidates[0]["command"] if candidates else None,
            "top_human": candidates[0]["human"] if candidates else None,
            "latency_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            "engine": f"pikapro-{self.pikapro_version} singles", "acting_slots": [0],
        }

    def _active_request(self, mem: Any, m: OwnMonSpec) -> dict[str, Any]:
        pp_store = getattr(mem, "own_move_pp", {}).get(m.species_id, {})
        dis = getattr(mem, "own_disabled_moves", {}).get(m.species_id, set())
        lock_fn = getattr(mem, "own_move_locked_out", None)
        stayed = mem.own_turns_on_field.get(m.species_id, 0) >= 1
        locked = mem.own_choice_locked_move.get(m.species_id)
        if locked not in m.move_ids:
            locked = None
        moves = []
        for mv in m.moves:
            mid = to_id(mv)
            cur_pp, max_pp = pp_store.get(mid, (8, 8))
            moves.append({
                "move": mv, "id": mid, "pp": cur_pp, "maxpp": max_pp,
                "target": str(self.dex["moves"].get(mid, {}).get("target") or "normal"),
                "disabled": bool(cur_pp <= 0 or mid in dis or (stayed and mid in ("fakeout", "firstimpression"))
                                 or (locked is not None and mid != locked)
                                 or (lock_fn is not None and lock_fn(m.species_id, mid))),
            })
        if moves and all(mv["disabled"] for mv in moves):
            for mv in moves:  # the game never leaves zero moves: Struggle/Encore cases keep one choosable
                if mv["pp"] > 0:
                    mv["disabled"] = False
                    break
        entry: dict[str, Any] = {"moves": moves}
        if m.can_mega and not mem.own_mega_used:
            entry["canMegaEvo"] = True
        if m.species_id in getattr(mem, "own_trapped", {}):
            entry["trapped"] = True
        return entry
