"""Bridge from Switch 1.3.0 battle state to the Battle Helper Reg M-D damage calculator.

Uses :class:`~src.battle_helper.service.BattleHelperService` and the pinned Pokémon Showdown
Champions Node worker (``tools/champions_engine/engine_worker.js``) so Switch shadow play
gets exact Regulation M-D Lv50 damage ranges, KO assessments, spread modifiers, incoming
threats, and speed order directly alongside the policy's Top-3 recommendations.
"""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from config.regulation import REGULATION
from src.battle_helper.contracts import (
    BattleSnapshot,
    CandidateBundle,
    Coverage,
    FieldConditions,
    FieldEffect,
    Phase,
    PokemonState,
    Provenance,
    RevealedMove,
    SetCandidate,
    SlotId,
    from_own_team,
    known_fact,
    manual,
    observed,
    unknown_fact,
)
from src.battle_helper.damage import DamageQuery, queries_for_attacker
from src.battle_helper.dex import get_dex, to_id
from src.battle_helper.mega_scenarios import apply_mega_choices, available_mega_choices
from src.battle_helper.results import AnalysisSnapshot
from src.battle_helper.results import MoveDamageResult
from src.battle_helper.service import BattleHelperService, HelperConfig
from src.battle_helper.spec import load_team_paste
from src.battle_helper.stats import HpObservation, StatSpread, StatSystem, hp_observed_exact
from src.cv_bridge.opp_item_inference import DamageRange, SetSpec
from src.cv_bridge.switch_live_advisor import OwnMonSpec, SwitchBattleMemory, is_mega_form_of

_WEATHER_TO_HELPER: dict[str, str] = {
    "snow": "snowscape",
    "hail": "snowscape",
    "snowscape": "snowscape",
    "sunnyday": "sunnyday",
    "sun": "sunnyday",
    "raindance": "raindance",
    "rain": "raindance",
    "sandstorm": "sandstorm",
    "sand": "sandstorm",
}

_TERRAIN_TO_HELPER: dict[str, str] = {
    "grassyterrain": "grassyterrain",
    "psychicterrain": "psychicterrain",
    "electricterrain": "electricterrain",
    "mistyterrain": "mistyterrain",
}

_SIDE_COND_TO_HELPER: dict[str, str] = {
    "auroraveil": "auroraveil",
    "tailwind": "tailwind",
    "reflect": "reflect",
    "lightscreen": "lightscreen",
    "safeguard": "safeguard",
    "mist": "mist",
    "stealthrock": "stealthrock",
}


def multihit_hits(move_id: str) -> tuple[int, int] | None:
    """Hit count range of a multi-hit move (Icicle Spear 2-5, Dragon Darts 2, Triple Axel 3), else None."""
    entry = get_dex().move(move_id) or {}
    mh = entry.get("multihit")
    if isinstance(mh, int) and mh > 1:
        return mh, mh
    if isinstance(mh, (list, tuple)) and len(mh) == 2:
        return int(mh[0]), int(mh[1])
    return None


def multihit_ko_text(res: MoveDamageResult) -> str | None:
    """KO text for a multi-hit move. The engine's rolls are for one hit (note ``multihit_single_hit_rolls``),
    so a plain "3HKO" would read as three uses; say "per hit" and how many hits KO instead."""
    sel = res.selected
    notes = (*res.notes, *(sel.notes if sel is not None else ()))
    if "multihit_single_hit_rolls" not in notes:
        return None
    if res.status_move or res.feasibility.immune or sel is None or sel.distribution is None:
        return None
    dist = sel.distribution
    rem = max(1, sel.target_hp.high if sel.target_hp is not None else dist.max_hp)
    best_h, worst_h = dist.hits_to_ko(rem)
    hits = multihit_hits(res.move_id)
    if hits is not None and worst_h is not None and worst_h <= hits[0]:
        return "per hit · OHKO"
    if best_h is None:
        return "per hit"
    count = str(best_h) if worst_h in (None, best_h) else f"{best_h}–{worst_h}"
    return f"per hit · KO in {count} hits"


def _short_ko_label(res: MoveDamageResult) -> str:
    if res.status_move:
        return "Status"
    if res.feasibility.immune:
        return f"Immune ({res.feasibility.immune_reason})" if res.feasibility.immune_reason else "Immune"
    multihit = multihit_ko_text(res)
    if multihit is not None:
        return multihit
    if not res.has_damage or res.selected is None or res.selected.distribution is None:
        return "—"
    dist = res.selected.distribution
    thp = res.selected.target_hp
    rem = thp.high if thp is not None else dist.max_hp
    best_h, worst_h = dist.hits_to_ko(max(1, rem))
    ko_frac = dist.ko_fraction(max(1, rem))
    if ko_frac >= 0.999:
        return "OHKO"
    if ko_frac > 0.0:
        return f"{round(ko_frac * 100)}% OHKO"
    if best_h == 2 and worst_h == 2:
        return "2HKO"
    if best_h == 2:
        return "2-3HKO" if worst_h == 3 else "2HKO+"
    if best_h == 3 and worst_h == 3:
        return "3HKO"
    if best_h is not None and best_h <= 4:
        return f"{best_h}HKO"
    return "5HKO+"


def _serialize_move_result(
    res: MoveDamageResult,
    *,
    attacker_slot: int | None,
    target_slot: int | None,
) -> dict[str, Any]:
    sel = res.selected
    dist = sel.distribution if sel is not None else None
    min_pct, max_pct = dist.percent_range if dist is not None else (0.0, 0.0)
    env_min, env_max = res.envelope_percent if res.envelope_percent is not None else (min_pct, max_pct)
    return {
        "attacker_slot": attacker_slot,
        "attacker_id": res.attacker_id.split(":", 1)[-1],
        "attacker": res.attacker_label,
        "move_id": res.move_id,
        "move": res.move_label,
        "move_type": res.move_type,
        "category": res.category,
        "target_slot": target_slot,
        "target_id": res.target_id.split(":", 1)[-1],
        "target": res.target_label,
        "min_pct": round(float(min_pct), 1),
        "max_pct": round(float(max_pct), 1),
        "env_min_pct": round(float(env_min), 1),
        "env_max_pct": round(float(env_max), 1),
        "min_hp": int(dist.low) if dist is not None else 0,
        "max_hp": int(dist.high) if dist is not None else 0,
        "target_max_hp": int(dist.max_hp) if dist is not None else 0,
        "ko": _short_ko_label(res),
        "is_spread": bool(res.is_spread),
        "effectiveness": res.type_effectiveness,
        "immune": bool(res.feasibility.immune),
        "immune_reason": res.feasibility.immune_reason or None,
        "status_move": bool(res.status_move),
        "candidate": sel.candidate_label if sel is not None else "",
    }


def _own_sets_from_team_file(
    team_path: Path,
    own_specs: Sequence[OwnMonSpec],
) -> dict[str, dict[str, Any]]:
    """Build BattleHelper ``own_sets`` keyed by ``us:<species_id>``."""
    parsed_by_id: dict[str, Any] = {}
    try:
        members, _issues = load_team_paste(team_path)
        for m in members:
            parsed_by_id[to_id(m.species)] = m
    except Exception:
        parsed_by_id = {}

    own_sets: dict[str, dict[str, Any]] = {}
    for spec in own_specs:
        eid = f"us:{spec.species_id}"
        pm = parsed_by_id.get(spec.species_id)
        if pm is not None:
            own_sets[eid] = {
                "species": pm.species,
                "item": pm.item,
                "ability": pm.ability,
                "nature": pm.spread.nature,
                "spread": pm.spread,
                "moves": list(pm.moves),
                "final_stats": {"hp": spec.max_hp, **dict(spec.stats)},
            }
        else:
            own_sets[eid] = {
                "species": spec.species,
                "item": spec.item,
                "ability": spec.ability,
                "nature": spec.nature,
                "moves": list(spec.moves),
                "final_stats": {"hp": spec.max_hp, **dict(spec.stats)},
            }
    return own_sets


def _build_snapshot_from_memory(
    mem: SwitchBattleMemory,
    *,
    sequence: int,
    use_inferred_items: bool = True,
    battle_format: str = "doubles",
) -> tuple[BattleSnapshot, dict[str, int], dict[str, int]]:
    """Convert ``SwitchBattleStateMachine`` / ``SwitchBattleMemory`` into a ``BattleSnapshot``.

    ``use_inferred_items`` puts an opponent's inferred Assault Vest / Choice item in as an INFERRED fact; the item
    checks themselves build without it so their own candidate sets decide the item."""
    evidence = getattr(mem, "opp_item_evidence", None)
    # Ranked Singles: one active per side (your plate is own slot 0, theirs opp slot 1; both are side "A"),
    # bring 3. Slot maps keep the plate indices so the Switch Play helper view keys stay by position.
    singles = battle_format == "singles"
    format_id = REGULATION.singles_format if singles else REGULATION.doubles_format
    bring = 3 if singles else 4
    dex = get_dex(format_id=format_id)
    ov = getattr(mem, "manual_overrides", {}) or {}
    has_fixed = hasattr(mem, "own_slots") and hasattr(mem, "opp_slots")

    mons: dict[str, PokemonState] = {}
    actives: dict[tuple[str, SlotId], str] = {}
    own_slot_by_eid: dict[str, int] = {}
    opp_slot_by_eid: dict[str, int] = {}

    # 1) Own active & brought mons
    own_active_map: dict[str, SlotId] = {}
    if has_fixed:
        for idx, sl in enumerate(mem.own_slots[:2]):
            if singles and idx != 0:
                continue
            if sl.has_occupant and sl.species_id and sl.species_id in mem.own_by_id:
                slot_lbl: SlotId = "A" if idx == 0 else "B"
                own_active_map[sl.species_id] = slot_lbl
                own_slot_by_eid[f"us:{sl.species_id}"] = idx
    else:
        for idx, sp in enumerate(mem.own_actives[:2]):
            if sp in mem.own_by_id:
                slot_lbl = "A" if idx == 0 else "B"
                own_active_map[sp] = slot_lbl
                own_slot_by_eid[f"us:{sp}"] = idx

    own_ids = list(own_active_map.keys())
    for sp in mem.own_brought:
        if sp in mem.own_by_id and sp not in own_ids:
            own_ids.append(sp)
    for m in mem.own_specs:
        if len(own_ids) >= bring:
            break
        if m.species_id not in own_ids:
            own_ids.append(m.species_id)

    for r_idx, sp in enumerate(own_ids[:bring]):
        spec = mem.own_by_id[sp]
        eid = f"us:{sp}"
        slot = own_active_map.get(sp)
        if slot is not None:
            actives[("us", slot)] = eid
        cur_hp, max_hp = mem.own_hp.get(sp, (spec.max_hp, spec.max_hp))
        is_fnt = sp in mem.own_fainted or cur_hp <= 0
        is_mega = is_mega_form_of(mem.own_mega_species, sp, getattr(mem, "dex", None))
        cur_species_name = spec.species
        ability_name = spec.ability
        if is_mega and mem.own_mega_species:
            m_entry = dex.species(mem.own_mega_species)
            if m_entry is not None:
                cur_species_name = str(m_entry.get("name") or cur_species_name)
                raw_abs = m_entry.get("abilities") or []
                abs_list = list(raw_abs.values()) if isinstance(raw_abs, dict) else list(raw_abs)
                if abs_list:
                    ability_name = str(abs_list[0])
        bmap = dict(mem.own_boosts.get(sp, {}))
        own_st = getattr(mem, "own_status", {}).get(sp)
        hp_obs = HpObservation(fainted=True, current=0, maximum=max_hp) if is_fnt else hp_observed_exact(cur_hp, max_hp)
        # A berry/Focus Sash/... seen used up (or knocked off): the engine treats the item as gone.
        gone_item = getattr(mem, "own_consumed_items", {}).get(sp)
        item_kw: dict[str, Any] = (
            {"item": observed(""), "original_item": from_own_team(spec.item), "notes": ("item_absent",)}
            if gone_item
            else {"item": from_own_team(spec.item) if spec.item else from_own_team("")}
        )
        mons[eid] = PokemonState(
            entity_id=eid,
            side="us",
            roster_index=r_idx,
            slot=slot,
            species=observed(cur_species_name),
            types=observed((mem.own_type_changes[sp],)) if sp in mem.own_type_changes else unknown_fact(),
            base_species=from_own_team(spec.species),
            level=50,
            **item_kw,
            ability=from_own_team(ability_name) if ability_name else from_own_team(""),
            status=observed(own_st) if own_st else unknown_fact(),
            hp=observed(hp_obs),
            boosts=observed(bmap),
            fainted=observed(is_fnt),
            revealed_moves=tuple(RevealedMove(move_id=mid, provenance=Provenance.OWN_TEAM_PROFILE) for mid in spec.move_ids),
            final_stats=from_own_team({"hp": spec.max_hp, **dict(spec.stats)}),
            mega_evolved=observed(is_mega),
            mega_capable=from_own_team(spec.can_mega),
            display_name=cur_species_name,
        )

    # 2) Opponent active & revealed/preview mons
    opp_active_map: dict[str, SlotId] = {}
    if has_fixed:
        for idx, sl in enumerate(mem.opp_slots[:2]):
            if singles and idx != 1:
                continue
            if sl.has_occupant and sl.species_id and sl.species_id != "unknown":
                slot_lbl = "A" if (idx == 0 or singles) else "B"
                opp_active_map[sl.species_id] = slot_lbl
                opp_slot_by_eid[f"them:{sl.species_id}"] = idx
    else:
        for idx, sp in enumerate(mem.opp_actives[:2]):
            if sp and sp != "unknown":
                slot_lbl = "A" if idx == 0 else "B"
                opp_active_map[sp] = slot_lbl
                opp_slot_by_eid[f"them:{sp}"] = idx

    opp_ids: list[str] = list(opp_active_map.keys())
    for sp in list(mem.opp_confirmed_brought) + [s for s in mem.enemy_team if s != "unknown"]:
        if sp and sp != "unknown" and sp not in opp_ids:
            opp_ids.append(sp)

    for r_idx, sp in enumerate(opp_ids[:6]):
        eid = f"them:{sp}"
        slot = opp_active_map.get(sp)
        if slot is not None:
            actives[("them", slot)] = eid
        dex_entry = dex.species(sp)
        sp_name = str(dex_entry.get("name")) if dex_entry else sp.title()
        is_mega = is_mega_form_of(mem.opp_mega_species, sp, getattr(mem, "dex", None))
        cur_name = sp_name
        if is_mega and mem.opp_mega_species:
            m_entry = dex.species(mem.opp_mega_species)
            if m_entry is not None:
                cur_name = str(m_entry.get("name") or sp_name)
        pct = int(mem.opp_hp.get(sp, 100))
        is_fnt = sp in mem.opp_fainted or pct <= 0
        hp_obs = HpObservation(fainted=True, percent=0) if is_fnt else HpObservation(percent=max(1, min(100, pct)))
        item_val = mem.opp_revealed_item.get(sp)
        ab_val = mem.opp_revealed_ability.get(sp)
        bmap = dict(mem.opp_boosts.get(sp, {}))
        opp_st = getattr(mem, "opp_status", {}).get(sp)
        boost_fact = manual(bmap) if sp in (ov.get("opp_boosts") or {}) else observed(bmap)
        inferred = evidence.inferred_item(sp) if (evidence is not None and use_inferred_items and not item_val) else None
        if item_val:
            item_fact = manual(item_val) if sp in (ov.get("opp_revealed_item") or {}) else observed(item_val)
        elif inferred is not None:
            item_fact = known_fact(inferred.item, Provenance.INFERRED, entity_id=eid, field_name="item",
                                   notes=(inferred.reason,))
        else:
            item_fact = PokemonState(entity_id=eid, side="them").item
        ab_fact = (
            (manual(ab_val) if sp in (ov.get("opp_revealed_ability") or {}) else observed(ab_val))
            if ab_val
            else PokemonState(entity_id=eid, side="them").ability
        )
        rev_moves = tuple(
            RevealedMove(move_id=to_id(mv), provenance=Provenance.OBSERVED)
            for mv in mem.opp_revealed_moves.get(sp, [])
            if to_id(mv)
        )
        mons[eid] = PokemonState(
            entity_id=eid,
            side="them",
            roster_index=r_idx,
            slot=slot,
            species=observed(cur_name),
            types=observed((mem.opp_type_changes[sp],)) if sp in mem.opp_type_changes else unknown_fact(),
            base_species=observed(sp_name),
            level=50,
            item=item_fact,
            ability=ab_fact,
            status=observed(opp_st) if opp_st else unknown_fact(),
            hp=observed(hp_obs),
            boosts=boost_fact,
            fainted=observed(is_fnt),
            revealed_moves=rev_moves,
            mega_evolved=observed(True) if is_mega else PokemonState(entity_id=eid, side="them").mega_evolved,
            display_name=cur_name,
        )

    # 3) Field & Side Conditions
    weather_eff = None
    if mem.weather:
        wid = _WEATHER_TO_HELPER.get(to_id(mem.weather))
        if wid:
            weather_eff = FieldEffect(
                effect_id=wid,
                active=True,
                provenance=Provenance.MANUAL if "weather" in ov else Provenance.OBSERVED,
            )
    terrain_eff = None
    if mem.terrain:
        tid = _TERRAIN_TO_HELPER.get(to_id(mem.terrain))
        if tid:
            terrain_eff = FieldEffect(
                effect_id=tid,
                active=True,
                provenance=Provenance.MANUAL if "terrain" in ov else Provenance.OBSERVED,
            )
    pseudo: list[FieldEffect] = []
    if mem.trick_room:
        pseudo.append(
            FieldEffect(
                effect_id="trickroom",
                active=True,
                provenance=Provenance.MANUAL if "trick_room" in ov else Provenance.OBSERVED,
            )
        )
    us_sc: list[FieldEffect] = []
    for sc in sorted(mem.own_side_conditions):
        sid = _SIDE_COND_TO_HELPER.get(to_id(sc))
        if sid:
            us_sc.append(
                FieldEffect(
                    effect_id=sid,
                    active=True,
                    provenance=Provenance.MANUAL if "own_side_conditions" in ov else Provenance.OBSERVED,
                )
            )
    them_sc: list[FieldEffect] = []
    for sc in sorted(getattr(mem, "opp_side_conditions", set())):
        sid = _SIDE_COND_TO_HELPER.get(to_id(sc))
        if sid:
            them_sc.append(
                FieldEffect(
                    effect_id=sid,
                    active=True,
                    provenance=Provenance.OBSERVED,
                )
            )
    field_conds = FieldConditions(
        weather=weather_eff,
        terrain=terrain_eff,
        pseudo_weather=tuple(pseudo),
        side_conditions={"us": tuple(us_sc), "them": tuple(them_sc)},
    )

    enemy_preview = tuple(
        str(dex.species(sp).get("name")) if dex.species(sp) else sp.title()
        for sp in mem.enemy_team
        if sp and sp != "unknown"
    )
    own_preview = tuple(m.species for m in mem.own_specs)

    snap = BattleSnapshot(
        battle_id=f"switch_b{mem.battle_index}",
        session_id="switch_live",
        sequence=sequence,
        turn=observed(max(1, mem.turn)),
        phase=Phase.TURN_DECISION,
        capture_time_ns=time.monotonic_ns(),
        format_id=format_id,
        mons=mons,
        actives=actives,  # type: ignore[arg-type]
        preview_roster={"us": own_preview, "them": enemy_preview},
        brought={"us": tuple(f"us:{sp}" for sp in own_ids[:bring]), "them": tuple(f"them:{sp}" for sp in opp_ids[:bring])},
        field_conditions=field_conds,
        coverage=Coverage(fields_present=("slots", "hp", "field"), integrity_ok=True),
        source="switch_advisor",
        fainted_species={
            "us": tuple(mem.own_by_id[sp].species for sp in sorted(mem.own_fainted) if sp in mem.own_by_id),
            "them": tuple(
                str(dex.species(sp).get("name")) if dex.species(sp) else sp.title()
                for sp in sorted(mem.opp_fainted)
            ),
        },
        mega_used_sides=("us",) if mem.own_mega_used else (),
    )
    return snap, own_slot_by_eid, opp_slot_by_eid


def annotate_recommendation_with_damage(
    rec: dict[str, Any] | None,
    damage_report: dict[str, Any] | None,
    mem: SwitchBattleMemory,
    mega_rows: Callable[[OwnMonSpec], list[dict[str, Any]]] | None = None,
) -> None:
    """Attach compact per-move damage labels onto ``rec['candidates']`` in place."""
    if not rec or not rec.get("ok") or rec.get("phase") != "TURN_DECISION":
        return
    if not damage_report or not damage_report.get("available"):
        return
    outgoing = damage_report.get("outgoing") or []
    if not outgoing:
        return

    has_fixed = hasattr(mem, "own_slots")
    slot_specs: list[OwnMonSpec | None] = [None, None]
    if has_fixed:
        for idx in (0, 1):
            sl = mem.own_slots[idx]
            if sl.has_occupant and sl.species_id in mem.own_by_id:
                slot_specs[idx] = mem.own_by_id[sl.species_id]
    else:
        for idx, sp in enumerate(mem.own_actives[:2]):
            if sp in mem.own_by_id:
                slot_specs[idx] = mem.own_by_id[sp]

    targets_to_annotate = list(rec.get("candidates") or [])
    if isinstance(rec.get("non_protect_alternative"), dict):
        targets_to_annotate.append(rec["non_protect_alternative"])

    for cand in targets_to_annotate:
        cmd = str(cand.get("command") or "")
        notes: list[dict[str, Any]] = []
        for slot_idx, part in enumerate(cmd.split(",")):
            if slot_idx > 1:
                break
            spec = slot_specs[slot_idx]
            if spec is None:
                continue
            toks = part.strip().split()
            if not toks or toks[0] != "move" or len(toks) < 2 or not toks[1].isdigit():
                continue
            mv_idx = int(toks[1]) - 1
            if not (0 <= mv_idx < len(spec.move_ids)):
                continue
            mv_id = spec.move_ids[mv_idx]
            mv_name = spec.moves[mv_idx]
            is_mega_turn = "mega" in toks[2:]
            tgt_slot: int | None = None
            for tok in toks[2:]:
                if tok in ("+1", "1"):
                    tgt_slot = 0
                elif tok in ("+2", "2"):
                    tgt_slot = 1

            # Never label a Mega command with base-form damage, even if the preview failed.
            rows = outgoing
            if is_mega_turn and not is_mega_form_of(mem.own_mega_species, spec.species_id, mem.dex):
                rows = mega_rows(spec) if mega_rows else []
            matched = [row for row in rows if row["attacker_slot"] == slot_idx and row["move_id"] == mv_id
                       and (tgt_slot is None or row["target_slot"] == tgt_slot)]

            if not matched:
                continue
            parts_txt: list[str] = []
            for r in matched:
                if r.get("status_move"):
                    continue
                if r.get("immune"):
                    parts_txt.append(f"→ {r['target']}: Immune")
                else:
                    ko_s = f" ({r['ko']})" if r.get("ko") and r["ko"] != "—" else ""
                    parts_txt.append(f"→ {r['target']} {r['min_pct']:.0f}–{r['max_pct']:.0f}%{ko_s}")
            if parts_txt:
                prefix = f"{'Mega ' if is_mega_turn else ''}{spec.species} {mv_name}"
                notes.append({
                    "slot": slot_idx,
                    "attacker": spec.species,
                    "move": mv_name,
                    "summary": f"{prefix}: " + " · ".join(parts_txt),
                    "targets": matched,
                })
        cand["damage_notes"] = notes


def apply_item_evidence(
    bundles: Sequence[CandidateBundle],
    ruled: Mapping[str, Mapping[str, str]],
    inferred: Mapping[str, str],
) -> tuple[CandidateBundle, ...]:
    """Candidate bundles consistent with the opponent item evidence (keys are species ids).

    A bundle holding a ruled-out item is dropped; if every bundle holds one, the builds stay and only that item is
    removed. An inferred item replaces the candidate's item so the set labels say what the numbers assume."""
    def _ruled(eid: str, cand: SetCandidate) -> bool:
        return bool(cand.item) and to_id(cand.item) in ruled.get(eid.split(":", 1)[-1], {})

    def _fix(eid: str, cand: SetCandidate) -> SetCandidate:
        item = inferred.get(eid.split(":", 1)[-1])
        if item and cand.item != item:
            return dataclasses.replace(cand, item=item, notes=(*cand.notes, "item_inferred"))
        if _ruled(eid, cand):
            return dataclasses.replace(cand, item=None, notes=(*cand.notes, "item_ruled_out"))
        return cand

    keep = [b for b in bundles if not any(_ruled(eid, c) and eid.split(":", 1)[-1] not in inferred
                                          for eid, c in b.assignment.items())]
    return tuple(
        dataclasses.replace(b, assignment={eid: _fix(eid, c) for eid, c in b.assignment.items()})
        for b in (keep or bundles)
    )


class _EngineRangeProvider:
    """``RangeProvider`` for the opponent item checks: one engine context per synthetic opposing set."""

    def __init__(self, service: BattleHelperService, snapshot: BattleSnapshot, own_sets: Mapping[str, Any]):
        self._service = service
        self._snap = snapshot
        self._own_sets = own_sets
        self._handles: dict[tuple, Any] = {}

    def _handle(self, opp_eid: str, spec: SetSpec) -> Any:
        key = (opp_eid, spec.species, tuple(sorted(spec.points.items())), spec.nature, spec.item, spec.ability)
        if key not in self._handles:
            values = {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, **dict(spec.points)}
            cand = SetCandidate(
                candidate_id=f"itemcheck:{len(self._handles)}",
                species=spec.species,
                spread=StatSpread(system=StatSystem.CHAMPIONS_POINTS, values=values, nature=spec.nature),
                item=spec.item,
                ability=spec.ability,
            )
            self._handles[key] = self._service.calculator.open_context(
                self._snap, own_sets=self._own_sets, candidates={opp_eid: cand}
            )
        return self._handles[key]

    def damage(self, attacker_eid: str, target_eid: str, move_id: str, spread_hit: bool,
               opp_eid: str, spec: SetSpec) -> DamageRange | None:
        if attacker_eid not in self._snap.mons or target_eid not in self._snap.mons:
            return None
        handle = self._handle(opp_eid, spec)
        raw = self._service.calculator.raw_damage(
            handle, [DamageQuery(attacker_eid, target_eid, move_id, spread_hit=spread_hit)]
        )
        res = next(iter(raw.values()), None) or {}
        max_hp = int(res.get("target_max_hp") or 0)
        rolls = [int(v) for v in (res.get("rolls") or ()) if v is not None]
        if not max_hp:
            return None
        return DamageRange(min(rolls) if rolls else 0, max(rolls) if rolls else 0, max_hp)

    def speeds(self, opp_eid: str, spec: SetSpec) -> Mapping[str, int] | None:
        handle = self._handle(opp_eid, spec)
        payload = self._service.engine.speed(handle.context_id)
        return {eid: int(entry.get("effective_spe") or 0) for eid, entry in (payload.get("speeds") or {}).items()}

    def close(self) -> None:
        for handle in self._handles.values():
            try:
                self._service.calculator.close_context(handle)
            except Exception:
                pass
        self._handles.clear()


def singles_usage_provider() -> Any:
    """In-game Ranked Singles usage (championsbattledata.com) for the Singles Battle Helper.

    The Battle Helper's own cache first; otherwise the newest Singles cache the Singles project fetched under
    ``build/`` (``cbd_*_singles*_cache.json``, same per-species records). None when neither exists.
    """
    import json as _json

    from src.battle_helper.providers.champions_battle_data import (
        ChampionsBattleDataProvider,
        load_champions_battle_data,
    )

    provider = load_champions_battle_data(battle_format="Singles")
    if provider is not None:
        return provider
    root = Path(__file__).resolve().parents[2] / "build"
    for path in sorted(root.glob("cbd_*_singles*_cache.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            data = _json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        prov = data.get("provenance") or {}
        if prov.get("format") != "Singles" or not isinstance(data.get("species"), dict) or not data["species"]:
            continue
        return ChampionsBattleDataProvider({
            "schema_version": 1, "species": data["species"], "problems": [],
            "provenance": {"source": prov.get("source", "championsbattledata.com"), "format": "Singles",
                           "season": prov.get("season"), "fetched_at": prov.get("fetched_at", ""),
                           "regulation_confirmed": None, "population": "in-game Champions ranked battles"},
        }, path=path)
    return None


class SwitchDamageBridge:
    """Warm Battle Helper Reg M-D damage & speed calculator for Switch shadow play."""

    def __init__(
        self,
        team_path: Path,
        own_specs: Sequence[OwnMonSpec],
        *,
        enabled: bool = True,
        battle_format: str = "doubles",
    ):
        self.battle_format = battle_format
        self.team_path = Path(team_path)
        self.own_specs = list(own_specs)
        self.own_sets = _own_sets_from_team_file(self.team_path, self.own_specs)
        self.enabled = enabled
        self._service: BattleHelperService | None = None
        self._init_error: str | None = None
        self._seq = 0
        self._cache_key: Any = None
        self._cache_payload: dict[str, Any] | None = None
        self._mega_rows: dict[str, list[dict[str, Any]]] = {}
        self._damage_bundles: tuple[CandidateBundle, ...] = ()
        self._last: tuple[BattleSnapshot | None, AnalysisSnapshot | None, dict[str, int],
                          dict[str, int], int | None] = (None, None, {}, {}, None)
        self._last_item_mark: tuple | None = None

        if self.enabled:
            try:
                cfg = HelperConfig(
                    max_bundles=3,
                    max_inference_bundles=8,
                    max_meta_spreads_per_species=4,
                    max_incoming_candidate_moves=3,
                    include_meta_fallback=True,
                    include_public_teams=True,
                )
                fmt = REGULATION.singles_format if battle_format == "singles" else REGULATION.doubles_format
                dex = get_dex(format_id=fmt)
                extra = {"battle_data": singles_usage_provider()} if battle_format == "singles" else {}
                self._service = BattleHelperService(dex=dex, config=cfg, **{k: v for k, v in extra.items() if v is not None})
            except Exception as exc:
                self._init_error = f"{type(exc).__name__}: {exc}"
                self._service = None

    @property
    def available(self) -> bool:
        return self._service is not None

    @property
    def last_payload(self) -> dict[str, Any] | None:
        return self._cache_payload

    @property
    def service(self) -> BattleHelperService | None:
        return self._service

    @property
    def last_snapshot(self) -> BattleSnapshot | None:
        return self._last[0]

    @property
    def last_analysis(self) -> AnalysisSnapshot | None:
        return self._last[1]

    @property
    def last_own_slot_by_eid(self) -> dict[str, int]:
        return self._last[2].copy()

    @property
    def last_opp_slot_by_eid(self) -> dict[str, int]:
        return self._last[3].copy()

    @property
    def last_battle_index(self) -> int | None:
        return self._last[4]

    def clear_cache(self) -> None:
        self._last = (None, None, {}, {}, None)
        self._cache_key = None
        self._cache_payload = None
        self._mega_rows.clear()
        self._damage_bundles = ()
        self._last_item_mark = None

    def set_own_team(self, team_path: Path, own_specs: Sequence[OwnMonSpec]) -> None:
        """Hot-swap the user's Showdown team paste without restarting the warm Node engine."""
        self.team_path = Path(team_path)
        self.own_specs = list(own_specs)
        self.own_sets = _own_sets_from_team_file(self.team_path, self.own_specs)
        self.clear_cache()

    def close(self) -> None:
        if self._service is not None and self._service.engine is not None:
            try:
                self._service.engine.close()
            except Exception:
                pass
            self._service = None

    def _board_cache_key(self, mem: SwitchBattleMemory) -> Any:
        has_fixed = hasattr(mem, "own_slots") and hasattr(mem, "opp_slots")
        if has_fixed:
            own_k = tuple(
                (s.slot_index, s.status, s.species_id, mem.own_hp.get(s.species_id, (0, 0))[0] if s.species_id else None)
                for s in mem.own_slots[:2]
            )
            opp_k = tuple(
                (s.slot_index, s.status, s.species_id, mem.opp_hp.get(s.species_id, 100) if s.species_id else None)
                for s in mem.opp_slots[:2]
            )
        else:
            own_k = tuple((sp, mem.own_hp.get(sp, (0, 0))[0]) for sp in mem.own_actives[:2])
            opp_k = tuple((sp, mem.opp_hp.get(sp, 100)) for sp in mem.opp_actives[:2])
        return (
            mem.battle_index,
            getattr(mem, "active_team_id", ""),
            own_k,
            opp_k,
            tuple(mem.enemy_team),
            mem.own_mega_used,
            mem.own_mega_species,
            mem.opp_mega_species,
            mem.weather,
            mem.terrain,
            mem.trick_room,
            tuple(sorted(mem.own_side_conditions)),
            tuple(sorted(getattr(mem, "opp_side_conditions", set()))),
            tuple(sorted((k, tuple(sorted(v.items()))) for k, v in mem.own_boosts.items())),
            tuple(sorted((k, tuple(sorted(v.items()))) for k, v in mem.opp_boosts.items())),
            tuple(sorted(getattr(mem, "own_status", {}).items())),
            tuple(sorted(getattr(mem, "opp_status", {}).items())),
            tuple(sorted(getattr(mem, "own_consumed_items", {}).items())),
            tuple(sorted(mem.opp_revealed_item.items())),
            tuple(sorted(mem.opp_revealed_ability.items())),
            tuple(sorted(mem.own_type_changes.items())),
            tuple(sorted(mem.opp_type_changes.items())),
            tuple(sorted((k, tuple(v)) for k, v in mem.opp_revealed_moves.items())),
            mem.opp_item_evidence.state_key() if hasattr(mem, "opp_item_evidence") else None,
        )

    def _check_opp_items(self, mem: SwitchBattleMemory, rec: dict[str, Any] | None) -> None:
        """At each published TURN_DECISION: mark the board, then test the finished turns for opponent items."""
        evidence = getattr(mem, "opp_item_evidence", None)
        if evidence is None or self._service is None or rec is None or rec.get("phase") != "TURN_DECISION":
            return
        # Only a newly published decision marks the board: the runner also recomputes with the last advice while
        # the turn plays out, and a forced switch then would overwrite the turn's start with its end.
        key = (rec.get("battle_index", mem.battle_index), rec.get("turn"), rec.get("decision_rev"))
        if rec.get("turn") not in (None, mem.turn) or key == self._last_item_mark:
            return
        self._last_item_mark = key
        try:
            evidence.mark(mem)
            if (mem.turn - 1) not in evidence.marks:
                return
            snap, _, _ = _build_snapshot_from_memory(mem, sequence=self._seq, use_inferred_items=False,
                                                     battle_format=self.battle_format)
            provider = _EngineRangeProvider(self._service, snap, self.own_sets)
            try:
                for msg in evidence.evaluate(mem, provider):
                    mem._add_event(getattr(mem, "_last_decision_t_s", 0.0), "item", msg)
            finally:
                provider.close()
        except Exception as exc:  # the item checks must never break the damage panel
            mem._add_event(getattr(mem, "_last_decision_t_s", 0.0), "item", f"item check failed: {type(exc).__name__}")

    def _project_mega_damage(self, spec: OwnMonSpec) -> list[dict[str, Any]]:
        """Evaluate the stone holder once per board without changing the observed form or speed."""
        eid = f"us:{spec.species_id}"
        if eid in self._mega_rows:
            return self._mega_rows[eid]
        snap, _, own_slots, opp_slots, _ = self._last
        if not self._service or not snap or eid not in own_slots:
            return []
        options = available_mega_choices(snap, self._service.dex, self.own_sets).get(eid, ())
        choice = next((opt for opt in options if opt.choice_id == spec.mega_species_id), None)
        if not choice:
            return []
        projected, bundles = apply_mega_choices(snap, self._damage_bundles, {eid: options}, {eid: choice.choice_id})
        targets = [mon for mon in projected.actives_for("them") if not mon.fainted.value]
        queries = queries_for_attacker(projected.mons[eid], targets, spec.move_ids)
        selected = self._service.state.selected_bundle_id or (bundles[0].bundle_id if bundles else "")
        try:
            batch = self._service.damage.evaluate(projected, queries, bundles=bundles, own_sets=self.own_sets,
                                                  selected_bundle_id=selected)
        except (RuntimeError, ValueError):
            # A failed hypothetical context must not discard the live analysis or recommendations.
            return []
        rows = [_serialize_move_result(r, attacker_slot=own_slots[eid], target_slot=opp_slots.get(r.target_id))
                for r in batch.results if r.has_damage or r.feasibility.immune]
        self._mega_rows[eid] = rows
        return rows

    def compute(
        self,
        mem: SwitchBattleMemory,
        *,
        rec: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute live Reg M-D outgoing damage, incoming threats, and speed order."""
        if not self.enabled or self._service is None:
            return {"available": False, "error": self._init_error or "disabled", "outgoing": [], "incoming": [], "speed": []}

        has_own = bool(mem.own_actives)
        has_opp = bool(mem.opp_actives)
        if not has_own or not has_opp:
            return {"available": True, "ready": False, "outgoing": [], "incoming": [], "speed": []}

        self._check_opp_items(mem, rec)
        ckey = self._board_cache_key(mem)
        if ckey == self._cache_key and self._cache_payload is not None:
            payload = self._cache_payload
            self._last = self._cache_last  # a failed compute in between cleared it
            if rec is not None:
                annotate_recommendation_with_damage(rec, payload, mem, self._project_mega_damage)
            return payload

        t0 = time.perf_counter()
        self._seq += 1
        try:
            snap, own_slot_by_eid, opp_slot_by_eid = _build_snapshot_from_memory(mem, sequence=self._seq,
                                                                                 battle_format=self.battle_format)
            evidence = getattr(mem, "opp_item_evidence", None)
            ruled = evidence.ruled_out_items() if evidence is not None else {}
            inferred = {
                sp: inf.item for sp in mem.enemy_team
                if evidence is not None and sp not in mem.opp_revealed_item
                and (inf := evidence.inferred_item(sp)) is not None
            }
            hyps = self._service.hypotheses_for(snap)
            bundles = self._service.bundles_for(snap, hyps)
            if ruled or inferred:
                bundles = apply_item_evidence(bundles, ruled, inferred)
            analysis = self._service.analyze(snap, own_sets=self.own_sets, bundles=bundles, hypotheses=hyps)
        except Exception as exc:
            self._last = (None, None, {}, {}, None)
            return {"available": False, "error": f"{type(exc).__name__}: {exc}", "outgoing": [], "incoming": [], "speed": []}

        outgoing_rows = [
            _serialize_move_result(
                r,
                attacker_slot=own_slot_by_eid.get(r.attacker_id),
                target_slot=opp_slot_by_eid.get(r.target_id),
            )
            for r in analysis.outgoing
            if not r.status_move
        ]
        incoming_rows = []
        for th in analysis.incoming[:8]:
            r = th.result
            if r.status_move or not r.has_damage:
                continue
            item = _serialize_move_result(
                r,
                attacker_slot=opp_slot_by_eid.get(r.attacker_id),
                target_slot=own_slot_by_eid.get(r.target_id),
            )
            item["is_revealed"] = bool(th.is_revealed)
            item["source_label"] = th.source_label
            incoming_rows.append(item)

        speed_rows = []
        if analysis.speed and analysis.speed.profiles:
            for p in analysis.speed.profiles:
                bounds = p.bounds
                speed_rows.append({
                    "side": p.side,
                    "entity_id": p.entity_id.split(":", 1)[-1],
                    "species": p.label,
                    "min_spe": int(bounds[0]) if bounds is not None else None,
                    "max_spe": int(bounds[1]) if bounds is not None else None,
                    "exact": bool(p.is_exact),
                    "modifiers": list(p.modifiers),
                })
            speed_rows.sort(
                key=lambda x: (x["max_spe"] or 0, x["min_spe"] or 0),
                reverse=not bool(mem.trick_room),
            )

        h0 = analysis.hypotheses[0] if analysis.hypotheses else None
        matched_team = (
            getattr(h0, "name", None)
            or getattr(h0, "team_name", None)
            or getattr(h0, "source_name", None)
            or getattr(h0, "hypothesis_id", None)
            if h0 is not None
            else None
        )
        payload = {
            "available": True,
            "ready": True,
            "engine_version": analysis.engine_version,
            "latency_ms": round(1000.0 * (time.perf_counter() - t0), 1),
            "trick_room": bool(mem.trick_room),
            "matched_team": matched_team,
            "outgoing": outgoing_rows,
            "incoming": incoming_rows[:6],
            "speed": speed_rows,
        }
        self._cache_key = ckey
        self._cache_payload = payload
        self._mega_rows.clear()
        by_id = {bundle.bundle_id: bundle for bundle in bundles}
        self._damage_bundles = tuple(by_id[k] for k in analysis.speed.analyzed_bundle_ids if k in by_id)
        self._last = (snap, analysis, own_slot_by_eid, opp_slot_by_eid, mem.battle_index)
        self._cache_last = self._last
        if rec is not None:
            annotate_recommendation_with_damage(rec, payload, mem, self._project_mega_damage)
            payload["latency_ms"] = round(1000.0 * (time.perf_counter() - t0), 1)
        return payload


class FormatDamageBridges:
    """The damage bridge of the current Ranked format, with the interface of one ``SwitchDamageBridge``.

    The runner, the Switch Play helper view and the hooks keep one object; ``select`` switches it between the
    Doubles bridge and the Singles one (a disabled bridge when no Singles team is loaded, so a Singles board
    is never analysed as Doubles).
    """

    def __init__(self, doubles: SwitchDamageBridge):
        self._by_format: dict[str, SwitchDamageBridge] = {"doubles": doubles}
        self._current = doubles

    def add(self, battle_format: str, bridge: SwitchDamageBridge) -> None:
        self._by_format[battle_format] = bridge

    def select(self, battle_format: str) -> None:
        bridge = self._by_format.get(battle_format)
        if bridge is None:
            doubles = self._by_format["doubles"]
            bridge = SwitchDamageBridge(doubles.team_path, doubles.own_specs, enabled=False,
                                        battle_format=battle_format)
            self._by_format[battle_format] = bridge
        self._current = bridge

    @property
    def current(self) -> SwitchDamageBridge:
        return self._current

    def close(self) -> None:
        for bridge in self._by_format.values():
            bridge.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._current, name)

