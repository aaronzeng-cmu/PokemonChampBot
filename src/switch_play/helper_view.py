"""Publish the advisor's Battle Helper board as one immutable JSON response."""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from config.regulation import REGULATION
from src.battle_helper.contracts import BattleSnapshot, Phase, Provenance
from src.battle_helper.dex import get_dex, to_id
from src.battle_helper.providers.vgcpastes import base_species_id
from src.battle_helper.stats import CHAMPIONS_MAX_PER_STAT, STAT_IDS, champions_stat
from src.battle_helper.ui.presentation import (
    build_presentation, format_ko_line, format_move_label, pokemon_icon_key, pokemon_icon_missing,
    provenance_label,
)
from src.battle_helper.ui.speed_line import layout_speed_line
from src.cv_bridge.switch_damage_bridge import SwitchDamageBridge, multihit_ko_text

SCHEMA = "switch-play-helper-v1"
_SLOT_KEYS = {"them": ("opp_a", "opp_b"), "us": ("own_a", "own_b")}
_NO_USAGE = {"kind": "none", "label": "", "date": None}
_SPEED_LINE_WIDTH = 720  # Reference plot container width for collision lanes.


def _encode(view):
    return json.dumps(view, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _mode(mem, bridge, physical_screen):
    if bridge.last_analysis is not None and bridge.last_battle_index == mem.battle_index:
        return "battle"
    if not mem.battle_over and physical_screen != "RESULTS" and any(
        sp and sp != "unknown" for sp in mem.enemy_team
    ):
        return "preview"
    return "none"


def view_fingerprint(*, mem, bridge, physical_screen: str) -> str:
    service = bridge.service
    analysis = bridge.last_analysis
    sheet = [(m.species_id, m.item, m.ability, m.moves) for m in mem.own_specs]
    inputs = (
        _mode(mem, bridge, physical_screen), mem.battle_index, mem.turn, mem.active_team_id,
        id(analysis), analysis.input_sequence if analysis else None, mem.enemy_team,
        sorted(mem.own_fainted), sorted(mem.opp_fainted), sorted(mem.opp_seen_in_battle),
        sorted(mem.opp_confirmed_brought), mem.manual_overrides,
        sheet, id(service), id(service.battle_data) if service else None,
        id(service.meta) if service else None,
        service.team_index.version if service else "", service.dex.version if service else "",
        service.state.selected_bundle_id if service else "",
        service.state.pinned_hypothesis_id if service else "",
        sorted(service.state.rejected_hypothesis_ids) if service else (),
    )
    data = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _empty(fingerprint="empty", mode="none", battle_index=0, turn=0):
    return dict(
        schema=SCHEMA, fingerprint=fingerprint, mode=mode, battle_index=battle_index, turn=turn,
        available=False, error=None, engine_version="", dex_version="", usage_source=_NO_USAGE.copy(),
        battlers=dict.fromkeys((*_SLOT_KEYS["them"], *_SLOT_KEYS["us"])), scouting=[], damage=[],
        threats=[], sets=dict(mode="observed_only", mode_label="Observed only", mode_blurb="",
                              source_attribution="", hypotheses=[], bundles=[]), speed_line=None,
    )


class HelperViewBuilder:
    def __init__(self, bridge: SwitchDamageBridge) -> None:
        self._bridge = bridge
        self._published = ("empty", _encode(_empty()))

    @property
    def fingerprint(self) -> str:
        return self._published[0]

    def snapshot(self) -> tuple[str, bytes]:
        """Read one complete publication without accessing mutable battle state."""
        return self._published

    def update(self, mem, *, physical_screen: str) -> bool:
        """Run on the advisor loop after compute. Readers keep the preceding frame until publication."""
        args = dict(mem=mem, bridge=self._bridge, physical_screen=physical_screen)
        fingerprint = "error"
        mode = "none"
        try:
            mode = _mode(**args)
            fingerprint = view_fingerprint(**args)
            if fingerprint == self.fingerprint:
                return False
            body = _encode(build_helper_view(**args))
        except Exception as exc:
            view = _empty(fingerprint, mode, getattr(mem, "battle_index", 0), getattr(mem, "turn", 0))
            view["error"] = f"{type(exc).__name__}: {exc}"
            body = _encode(view)
        publication = (fingerprint, body)
        if publication == self._published:
            return False
        self._published = publication
        return True


def _pct(value):
    return None if value is None else round(max(0.0, min(100.0, value)), 1)


def _fields(obj, *names):
    fields = {key: getattr(obj, key) for key in names}
    return {key: list(value) if isinstance(value, tuple) else value for key, value in fields.items()}


def _stats(pairs):
    values = {name.lower(): value for name, value in pairs}
    return {name: values.get(name) for name in STAT_IDS}


def _usage(service, species, *, meta_only=False):
    """Use one provider per species, including its missing categories."""
    data = service.battle_data if service else None
    entry = data.get(species) if data and not meta_only else None
    if entry is not None:
        source = dict(kind="in_game", label="In-game ranked usage", date=data.generated_at or data.fetched_at or None)
        spread = entry.spreads[0].describe() if entry.spreads else None
        weight = "percent"
    else:
        entry = service.meta.get(species) if service and service.meta else None
        if entry is None:
            return _NO_USAGE, dict(items=[], abilities=[], moves=[], spread_text=None)
        source = dict(kind="pikalytics", label="Pikalytics", date=entry.data_date or service.meta.fetched_at or None)
        spread = entry.top_spread.describe() if entry.top_spread else None
        weight = "usage_pct"
    usage = {group: [dict(name=row.name, pct=_pct(getattr(row, weight))) for row in getattr(entry, group)]
             for group in ("items", "abilities", "moves")}
    usage["spread_text"] = spread
    return source, usage


def _scout(species_id, dex, usage, counts, revealed, fainted):
    entry = dex.species(species_id)
    name = entry["name"] if entry else species_id or "unknown"
    roster_id = base_species_id(dex, species_id)
    stats = _stats(dex.base_stat_pairs(name) if entry else ())
    speed = stats["spe"]
    bounds = None if speed is None else dict(
        low=champions_stat(speed, 0, stat="spe", nature="Brave"),
        high=champions_stat(speed, CHAMPIONS_MAX_PER_STAT, stat="spe", nature="Timid"),
    )
    return dict(
        species=name, icon=pokemon_icon_key(name), icon_missing=pokemon_icon_missing(name),
        types=list(entry["types"]) if entry else [], base_stats=stats, speed_range=bounds,
        items=usage["items"][:3], abilities=usage["abilities"][:2], moves=usage["moves"][:6],
        spread_text=usage["spread_text"], matched_team_count=counts[roster_id],
        revealed=roster_id in revealed, fainted=roster_id in fainted,
    )


def _sets(sets, keys):
    result = _fields(sets, "mode", "mode_label", "mode_blurb", "source_attribution")
    result["hypotheses"] = [
        _fields(h, "roster_name", "match_category", "match_reasons", "contradictions", "members_summary")
        for h in sets.hypotheses
    ]
    result["bundles"] = []
    for bundle in sets.bundles:
        row = _fields(bundle, "label", "selected", "weight_text", "coverage_note", "source_name", "source_url")
        row["members"] = [dict(_fields(m, "species", "spread_text", "item", "ability", "missing"),
                               slot_key=keys.get(m.entity_id)) for m in bundle.members]
        result["bundles"].append(row)
    return result


def _speed_line(presentation, keys):
    layout = layout_speed_line(presentation.speed_values, width=_SPEED_LINE_WIDTH, trick_room=presentation.trick_room)
    return dict(
        trick_room=layout.trick_room, caption=layout.caption,
        domain=_fields(layout.domain, "low", "high") if layout.domain else None,
        ticks=[_fields(t, "value", "frac") for t in layout.ticks],
        marks=[dict(_fields(m, "side", "species", "form_label", "frac", "frac_low", "frac_high", "lane",
                            "assumed", "value_text", "modifiers"), key=keys.get(m.entity_id),
                    icon=m.icon_key, exact=m.is_exact, interval=m.is_interval, unknown=m.is_unknown)
               for m in (*layout.marks, *layout.unknowns)],
    )


def _fixed(overrides, side, index, species_id):
    prefix = "own" if side == "us" else "opp"
    fixed = []
    slot = overrides.get(f"{prefix}_slot_{index}", {})
    if slot.get("species_id") == species_id:
        fixed.append("species")
        if slot.get("hp" if side == "us" else "hp_pct") is not None:
            fixed.append("hp")
    if side == "them":
        for field, key in (("boosts", "opp_boosts"), ("item", "opp_revealed_item"),
                           ("ability", "opp_revealed_ability")):
            if species_id in overrides.get(key, {}):
                fixed.append(field)
    return fixed


def _facts(mon, sheet, candidate, usage_pair, service):
    source, usage = usage_pair
    marginal = {}
    if candidate and candidate.source.kind == "meta_marginal":
        # The selected set and the species' preferred scouting provider may differ.
        from_game = service.battle_data and candidate.source.name == service.battle_data.label()
        _, marginal = _usage(service, candidate.species, meta_only=not from_game)
    facts = {}
    for field, group in (("item", "items"), ("ability", "abilities")):
        fact = getattr(mon, field)
        guess = getattr(candidate, field, None)
        if sheet is not None:
            value = dict(name=getattr(sheet, field) or None, state="team", pct=None, source="Your team")
        elif fact.known and fact.value and fact.provenance is Provenance.INFERRED:
            # Assault Vest / Choice item worked out from damage, Speed or moves (cv_bridge.opp_item_inference).
            value = dict(name=fact.value, state="inferred", pct=None, source="; ".join(fact.notes) or "Inferred")
        elif fact.known and fact.value:
            value = dict(name=fact.value, state="seen", pct=None, source=provenance_label(fact.provenance))
        elif guess:
            pct = next((s["pct"] for s in marginal.get(group, ()) if to_id(s["name"]) == to_id(guess)), None)
            value = dict(name=guess, state="likely", pct=pct, source=candidate.source.name)
        elif usage[group]:
            value = dict(**usage[group][0], state="likely", source=source["label"])
        else:
            value = dict(name=None, state="unknown", pct=None, source=None)
        facts[field] = value
    return facts


def _moves(mon, sheet, shares, dex):
    if sheet is not None:
        return [dict(name=name, pct=None, seen=False) for name in sheet.moves]
    by_id = {to_id(s["name"]): s for s in shares}
    result = {}
    for move in mon.revealed_moves:
        name = format_move_label(move.move_id, dex=dex)
        result[move.move_id] = dict(name=name, pct=by_id.get(move.move_id, {}).get("pct"), seen=True)
    for move_id, share in by_id.items():
        result.setdefault(move_id, dict(**share, seen=False))
    return list(result.values())[:4]


def _hp(mon, chip):
    hp = mon.hp.value
    if hp and hp.current is not None and hp.maximum:
        return dict(pct=_pct(100 * hp.current / hp.maximum), text=f"{hp.current}/{hp.maximum}")
    if hp and hp.percent is not None:
        return dict(pct=_pct(hp.percent), text=f"{hp.percent}%")
    return dict(pct=None, text=chip.hp_text)


def _battler(mem, mon, chip, index, presentation, selected, usage_pair, service, dex):
    eid = chip.entity_id
    species_id = eid.split(":", 1)[1]
    own = chip.side == "us"
    sheet = mem.own_by_id[species_id] if own else None
    ref = presentation.reference_for(eid)
    speed = next((s for s in presentation.speed_values if s.entity_id == eid), None)
    candidate = selected.assignment.get(eid) if selected and not own else None
    facts = _facts(mon, sheet, candidate, usage_pair, service)
    reference = _fields(ref, "ability_name", "ability_effect", "possible_abilities", "assumed_mega_label",
                        "effective_speed_text", "effective_speed_modifiers")
    reference.update(base_stats=_stats(ref.base_stats),
                     assumed_mega_stats=_stats(ref.assumed_mega_stats) if ref.assumed_mega_stats else None)
    return dict(
        key=_SLOT_KEYS[chip.side][index], side=chip.side, slot_index=index, entity_id=eid,
        species=chip.species, form_label=chip.form_label, icon=ref.icon_key, icon_missing=ref.icon_missing,
        types=list(mon.types.value or (dex.species(chip.species) or {}).get("types", [])), hp=_hp(mon, chip),
        status=chip.status or None, boosts={k: v for k, v in (mon.boosts.value or {}).items() if v},
        **facts, moves=_moves(mon, sheet, usage_pair[1]["moves"], dex),
        speed=dict(low=speed.low if speed else None, high=speed.high if speed else None,
                   exact=bool(speed and speed.is_exact), text=ref.effective_speed_text,
                   modifiers=list(ref.effective_speed_modifiers)),
        speed_vs=[], best_hit=None, biggest_threat=None, survival_text=None, reference=reference,
        fixed=_fixed(mem.manual_overrides, chip.side, index, species_id),
    )


def _hp_damage(result):
    """Damage in HP (lowest and highest roll) and the target's max HP, when the engine has rolls.

    The game shows the player's own Pokémon as HP numbers, not percentages.
    """
    dist = result.selected.distribution if result is not None and result.selected is not None else None
    if dist is None or not dist.rolls:
        return dict(hp_low=None, hp_high=None, hp_max=None)
    return dict(hp_low=int(dist.low), hp_high=int(dist.high), hp_max=int(dist.max_hp))


def _threat_text(threat, result):
    """The threat's damage text, marked "per hit" (with the hits that KO) for multi-hit moves."""
    multihit = multihit_ko_text(result) if result is not None else None
    return f"{threat.damage_text} {multihit}" if multihit else threat.damage_text


def _hit(result, keys, source):
    low, high = result.selected.percent_range
    return dict(attacker=result.attacker_label, attacker_key=keys.get(result.attacker_id),
                target=result.target_label, target_key=keys.get(result.target_id), move=result.move_label,
                move_type=result.move_type, min_pct=_pct(low), max_pct=_pct(high),
                ko_text=multihit_ko_text(result) or format_ko_line(result.ko), is_spread=result.is_spread,
                source=source, **_hp_damage(result))


def _damage_rows(rows, results, keys, presentation):
    output = []
    for row in rows:
        cells = []
        for cell in row.cells:
            result = results[cell.attacker_id, cell.move_id, cell.target_id]
            env_low, env_high = result.envelope_percent or (None, None)
            target_id = cell.target_id
            if cell.target_scope == "self":
                target_id = cell.attacker_id
            elif cell.target_scope == "ally":
                target_id = next((c.entity_id for c in presentation.chips_us if c.entity_id != cell.attacker_id), None)
            target = presentation.chip(target_id)
            cells.append(dict(
                target_key=keys.get(target_id), target=target.species if target else cell.target_label,
                min_pct=_pct(cell.range_low_pct), max_pct=_pct(cell.range_high_pct),
                env_min_pct=_pct(env_low), env_max_pct=_pct(env_high),
                ko_text=multihit_ko_text(result) or cell.ko_text,
                immune=result.feasibility.immune, status_move=cell.status_move, text=cell.primary_text,
            ))
        output.append(dict(move=row.move_label, **_fields(row, "move_type", "is_spread", "spread_label"), cells=cells))
    return output


def _battle(view, mem, service, snap, analysis, presentation, selected, usages, keys, dex):
    battlers = view["battlers"]
    for chip in (*presentation.chips_us, *presentation.chips_them):
        eid = chip.entity_id
        key = keys[eid]
        index = _SLOT_KEYS[chip.side].index(key)
        usage = usages.get(eid.split(":", 1)[1])
        if usage is None:  # Ally without an opponent scouting entry.
            usage = _usage(None, chip.species)
        battlers[key] = _battler(mem, snap.mons[eid], chip, index, presentation, selected, usage, service, dex)
    for cell in presentation.speed_cells:
        own, opp = battlers[keys[cell.our_id]], battlers[keys[cell.opp_id]]
        verdict = {"uncertain": "overlap", "unavailable": "unknown"}.get(cell.verdict, cell.verdict)
        own["speed_vs"].append(dict(key=opp["key"], species=opp["species"], verdict=verdict))
        inverse = {"faster": "slower", "slower": "faster"}.get(verdict, verdict)
        opp["speed_vs"].append(dict(key=own["key"], species=own["species"], verdict=inverse))

    # Rank with full precision before clipping the JSON percentages to the HP bar.
    results = {(r.attacker_id, r.move_id, r.target_id): r for r in analysis.outgoing}
    incoming_sources = {"revealed": "seen", "candidate_possible": "public_set", "meta_possible": "usage"}
    for chip in presentation.chips_them:
        hits = [r for r in analysis.outgoing if r.target_id == chip.entity_id and r.has_damage and not r.status_move]
        if hits:
            best = max(hits, key=lambda r: r.selected.percent_range[1])
            battlers[keys[chip.entity_id]]["best_hit"] = _hit(best, keys, "own")
    for chip in presentation.chips_us:
        eid, key = chip.entity_id, keys[chip.entity_id]
        rows = _damage_rows(presentation.damage_rows(eid), results, keys, presentation)
        view["damage"].append(dict(attacker_key=key, attacker=chip.species, rows=rows))
        threats = presentation.threat_group(eid)
        group = dict(defender_key=key, defender=chip.species, survival_text=threats.survival_text)
        incoming = {(t.result.attacker_id, t.result.move_id, t.result.target_id): t.result
                    for t in analysis.incoming_for(eid)}
        for category in ("revealed", "possible"):
            group[category] = [
                dict(attacker_key=keys.get(t.attacker_id), attacker=snap.mons[t.attacker_id].label(),
                     move=format_move_label(t.move_id, dex=dex),
                     damage_text=_threat_text(t, incoming.get((t.attacker_id, t.move_id, t.target_id))),
                     max_pct=_pct(t.max_percent), source_label=t.source_kind_label,
                     **_hp_damage(incoming.get((t.attacker_id, t.move_id, t.target_id))))
                for t in getattr(threats, category)
            ]
        view["threats"].append(group)
        battlers[key]["survival_text"] = threats.survival_text
        hits = [t for t in analysis.incoming_for(eid) if t.result.has_damage and not t.result.status_move]
        if hits:
            worst = max(hits, key=lambda t: t.result.selected.percent_range[1])
            battlers[key]["biggest_threat"] = _hit(worst.result, keys, incoming_sources.get(worst.kind))
    view["speed_line"] = _speed_line(presentation, keys)


def build_helper_view(*, mem, bridge, physical_screen: str) -> dict:
    mode = _mode(mem, bridge, physical_screen)
    fingerprint = view_fingerprint(mem=mem, bridge=bridge, physical_screen=physical_screen)
    view = _empty(fingerprint, mode, mem.battle_index, mem.turn)
    if mode == "none":
        return view

    service = bridge.service
    analysis = bridge.last_analysis if mode == "battle" else None
    dex = service.dex if service else get_dex(format_id=REGULATION.doubles_format)
    roster = mem.enemy_team[:6]
    snap = bridge.last_snapshot if analysis else BattleSnapshot(
        battle_id=f"switch_b{mem.battle_index}", phase=Phase.TEAM_PREVIEW, format_id=REGULATION.doubles_format,
        preview_roster={"them": tuple(sp for sp in roster if sp and sp != "unknown")},
    )
    hypotheses = analysis.hypotheses if analysis else (service.hypotheses_for(snap) if service else ())
    # Count published teams only: the service always appends an "unlisted build" alternative.
    published = [h for h in hypotheses
                 if not getattr(h, "is_unknown_alternative", False) and h.match_category != "unlisted"]
    counts = Counter(name for h in published for name in {base_species_id(dex, sp) for sp in h.roster})
    bundles = service.bundles_for(snap, hypotheses) if service else ()
    if analysis and analysis.speed.analyzed_bundle_ids:
        by_id = {bundle.bundle_id: bundle for bundle in bundles}
        bundles = [by_id[k] for k in analysis.speed.analyzed_bundle_ids if k in by_id]
    selected_id = service.state.selected_bundle_id if service else ""
    if analysis:
        selected_id = next((r.selected.candidate_id for r in analysis.outgoing if r.selected), selected_id)
    selected = next((b for b in bundles if b.bundle_id == selected_id), bundles[0] if bundles else None)
    # Present preview sets independently: the desktop board suppresses its panels without active slots.
    presentation = build_presentation(snapshot=snap if analysis else None, analysis=analysis,
                                      bundles=bundles, hypotheses=hypotheses, source_kind="live",
                                      selected_bundle_id=selected.bundle_id if selected else "", dex=dex)
    keys = {}
    if analysis:
        for side, slots in (("us", bridge.last_own_slot_by_eid), ("them", bridge.last_opp_slot_by_eid)):
            keys.update({eid: _SLOT_KEYS[side][i] for eid, i in slots.items()})
    view.update(available=service is not None, engine_version=analysis.engine_version if analysis else "",
                dex_version=analysis.dex_version if analysis else dex.version, sets=_sets(presentation.sets, keys))
    active_opponents = [chip.entity_id.split(":", 1)[1] for chip in presentation.chips_them]
    usages = {sp: _usage(service, sp) for sp in dict.fromkeys([*roster, *active_opponents])}
    sources = {}
    for source, _ in usages.values():
        sources.setdefault(source["kind"], source)
    view["usage_source"] = sources.get("in_game", sources.get("pikalytics", _NO_USAGE)).copy()
    seen = set(mem.opp_seen_in_battle).union(mem.opp_confirmed_brought, mem.opp_fainted, active_opponents)
    revealed = {base_species_id(dex, sp) for sp in seen}
    fainted = {base_species_id(dex, sp) for sp in mem.opp_fainted}
    view["scouting"] = [_scout(sp, dex, usages[sp][1], counts, revealed, fainted) for sp in roster]
    if analysis:
        _battle(view, mem, service, snap, analysis, presentation, selected, usages, keys, dex)
    return view
