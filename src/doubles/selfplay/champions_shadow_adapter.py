"""Opt-in, read-only Champions shadow adapter for the Milestone 6 confirmed NativeSlotPolicyV2 release.

Converts timestamped, player-visible Champions BattleSnapshot observations into a player-only
Showdown ChannelSession input, handles missing/unrevealed opposing fields explicitly, never
imports ActionExecutor or emits emulator taps, and fails closed with explicit fallback reasons.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from config.regulation import REGULATION
from src.battle_helper.contracts import BattleSnapshot, Phase, PokemonState, SLOTS
from src.battle_helper.dex import to_id
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro
from src.doubles.selfplay.restricted_capability import require


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELEASE = ROOT / 'tmp/m6-goal-slot-v2-release-01/release-manifest.json'
DECISION_PHASES = frozenset({
    Phase.TEAM_PREVIEW,
    Phase.TURN_DECISION,
    Phase.MOVE_SELECTION,
    Phase.TARGET_SELECTION,
    Phase.FORCE_SWITCH,
})

_WEATHER_MAP = {
    'sun': 'SunnyDay', 'sunnyday': 'SunnyDay', 'harshsunlight': 'SunnyDay',
    'rain': 'RainDance', 'raindance': 'RainDance',
    'sand': 'Sandstorm', 'sandstorm': 'Sandstorm',
    'snow': 'Snow', 'hail': 'Snow',
}
_TERRAIN_MAP = {
    'electric': 'Electric Terrain', 'electricterrain': 'Electric Terrain',
    'grassy': 'Grassy Terrain', 'grassyterrain': 'Grassy Terrain',
    'psychic': 'Psychic Terrain', 'psychicterrain': 'Psychic Terrain',
    'misty': 'Misty Terrain', 'mistyterrain': 'Misty Terrain',
}
_STATUS_MAP = {
    'brn': 'brn', 'burn': 'brn',
    'par': 'par', 'paralysis': 'par',
    'psn': 'psn', 'poison': 'psn',
    'tox': 'tox', 'badlypoisoned': 'tox',
    'slp': 'slp', 'sleep': 'slp',
    'frz': 'frz', 'freeze': 'frz',
}


@dataclass(frozen=True)
class ShadowRecommendation:
    sequence: int
    turn: int | None
    phase: str
    command: str | None
    value: float | None
    log_prob: float | None
    latency_ms: float | None
    fallback_reason: str | None
    own_actives: tuple[str, ...]
    foe_actives: tuple[str, ...]
    uncertainty: dict[str, int]


def _hp_condition(mon: PokemonState, *, is_own: bool) -> str:
    if mon.fainted.known and mon.fainted.value is True:
        return '0 fnt'
    status = ''
    if mon.status.known and mon.status.value:
        status = _STATUS_MAP.get(to_id(str(mon.status.value)), '')
    suffix = f' {status}' if status else ''
    if mon.hp.known and mon.hp.value is not None:
        hp = mon.hp.value
        if getattr(hp, 'fainted', False):
            return '0 fnt'
        if is_own and hp.current is not None and hp.maximum:
            if hp.current <= 0:
                return '0 fnt'
            return f'{hp.current}/{hp.maximum}{suffix}'
        pct = hp.percent
        if pct is not None:
            p = int(round(max(0.0, min(100.0, float(pct)))))
            if p <= 0:
                return '0 fnt'
            return f'{p}/100{suffix}'
    return f'100/100{suffix}'


def _species_name(mon: PokemonState) -> str | None:
    if mon.species.known and mon.species.value:
        return str(mon.species.value)
    if mon.base_species.known and mon.base_species.value:
        return str(mon.base_species.value)
    return None


def _pack_own_team(own_mons: list[PokemonState]) -> str:
    entries = []
    for mon in own_mons[:6]:
        sp = _species_name(mon) or 'Pikachu'
        item = to_id(str(mon.item.value)) if (mon.item.known and mon.item.value) else ''
        ability = to_id(str(mon.ability.value)) if (mon.ability.known and mon.ability.value) else ''
        moves = ','.join(to_id(m.move_id) for m in mon.revealed_moves[:4] if m.move_id) or 'struggle'
        entries.append(f'{sp}||{item}|{ability}|{moves}||||||50|')
    return ']'.join(entries)


def _side_pokemon_entry(mon: PokemonState, *, is_active: bool) -> dict[str, Any]:
    sp = _species_name(mon) or 'Pikachu'
    moves = [to_id(m.move_id) for m in mon.revealed_moves[:4] if m.move_id]
    if not moves:
        moves = ['struggle']
    stats = {'atk': 100, 'def': 100, 'spa': 100, 'spd': 100, 'spe': 100}
    if mon.final_stats.known and mon.final_stats.value:
        for k in stats:
            val = mon.final_stats.value.get(k)
            if isinstance(val, (int, float)) and val > 0:
                stats[k] = int(val)
    return {
        'ident': f'p1: {sp}',
        'details': f'{sp}, L50',
        'condition': _hp_condition(mon, is_own=True),
        'active': is_active,
        'stats': stats,
        'moves': moves,
        'baseAbility': to_id(str(mon.ability.value)) if (mon.ability.known and mon.ability.value) else '',
        'item': to_id(str(mon.item.value)) if (mon.item.known and mon.item.value) else '',
        'pokeball': 'pokeball',
    }


def _active_move_slot(mon: PokemonState, dex, *, can_mega: bool) -> dict[str, Any]:
    move_entries = []
    for m in mon.revealed_moves[:4]:
        mid = to_id(m.move_id)
        if not mid:
            continue
        meta = dex.move(mid) if dex is not None and hasattr(dex, 'move') else None
        target = getattr(meta, 'target', None) or 'normal'
        maxpp = int(getattr(meta, 'pp', None) or 16)
        name = getattr(meta, 'name', None) or mid
        move_entries.append({
            'move': name,
            'id': mid,
            'pp': maxpp,
            'maxpp': maxpp,
            'target': target,
            'disabled': False,
        })
    entry: dict[str, Any] = {'moves': move_entries}
    if can_mega:
        entry['canMegaEvo'] = True
    return entry


def _build_channel_inputs(snapshot: BattleSnapshot, dex) -> tuple[list[str], dict[str, Any], str, dict[str, int]] | tuple[None, None, None, str]:
    """Convert a player-visible Champions BattleSnapshot into Showdown channel lines + request JSON."""
    fmt = (snapshot.format_id or '').lower()
    if fmt and 'singles' in fmt:
        return None, None, None, 'unsupported_format_singles'

    if snapshot.phase not in DECISION_PHASES:
        return None, None, None, f'non_decision_phase:{snapshot.phase.value}'

    own_actives = [snapshot.active('us', s) for s in SLOTS]
    foe_actives = [snapshot.active('them', s) for s in SLOTS]
    own_bench = list(snapshot.bench_for('us'))
    foe_bench = list(snapshot.bench_for('them'))

    # Assemble ordered own roster: live actives first, then bench (up to 6).
    own_ordered: list[PokemonState] = [m for m in own_actives if m is not None] + own_bench
    foe_ordered: list[PokemonState] = [m for m in foe_actives if m is not None] + foe_bench

    uncertainty = {
        'unknown_foe_reserves': max(0, 4 - len(foe_ordered)),
        'unknown_foe_moves': sum(max(0, 4 - len(m.revealed_moves)) for m in foe_ordered),
        'unknown_foe_items': sum(0 if (m.item.known and m.item.value) else 1 for m in foe_ordered),
        'unknown_foe_abilities': sum(0 if (m.ability.known and m.ability.value) else 1 for m in foe_ordered),
    }

    lines = [
        '|player|p1|us|',
        '|player|p2|them|',
        '|gametype|doubles',
        f'|tier|{REGULATION.doubles_format}',
        '|clearpoke',
    ]

    if snapshot.phase == Phase.TEAM_PREVIEW:
        own_prev = list(snapshot.preview_roster.get('us', ())) or [sp for m in own_ordered if (sp := _species_name(m))]
        foe_prev = list(snapshot.preview_roster.get('them', ())) or [sp for m in foe_ordered if (sp := _species_name(m))]
        if len(own_prev) < 4 or len(foe_prev) < 4:
            return None, None, None, 'incomplete_preview_roster'
        for sp in own_prev[:6]:
            lines.append(f'|poke|p1|{sp}, L50|')
        for sp in foe_prev[:6]:
            lines.append(f'|poke|p2|{sp}, L50|')
        lines.append('|teampreview|4')
        packed = ']'.join(f'{sp}||||||||||50|' for sp in own_prev[:6])
        req = {
            'teamPreview': True,
            'maxChosenTeamSize': 4,
            'side': {
                'name': 'us',
                'id': 'p1',
                'pokemon': [
                    {
                        'ident': f'p1: {sp}',
                        'details': f'{sp}, L50',
                        'condition': '100/100',
                        'active': False,
                        'stats': {'atk': 100, 'def': 100, 'spa': 100, 'spd': 100, 'spe': 100},
                        'moves': ['struggle'],
                        'baseAbility': '',
                        'item': '',
                        'pokeball': 'pokeball',
                    }
                    for sp in own_prev[:6]
                ],
            },
            'rqid': max(1, int(snapshot.sequence or 1)),
        }
        return lines, req, packed, uncertainty

    # Active battle decision phases require at least one live own active and one foe active.
    if not any(m is not None and _species_name(m) for m in own_actives):
        return None, None, None, 'missing_own_active_slots'
    if not any(m is not None and _species_name(m) for m in foe_actives):
        return None, None, None, 'missing_foe_active_slots'

    for m in own_ordered[:6]:
        sp = _species_name(m)
        if sp:
            lines.append(f'|poke|p1|{sp}, L50|')
    for m in foe_ordered[:6]:
        sp = _species_name(m)
        if sp:
            lines.append(f'|poke|p2|{sp}, L50|')
    lines.append('|start')

    slot_letters = ('a', 'b')
    for idx, m in enumerate(own_actives):
        if m is not None and (sp := _species_name(m)):
            lines.append(f'|switch|p1{slot_letters[idx]}: {sp}|{sp}, L50|{_hp_condition(m, is_own=True)}')
    for idx, m in enumerate(foe_actives):
        if m is not None and (sp := _species_name(m)):
            lines.append(f'|switch|p2{slot_letters[idx]}: {sp}|{sp}, L50|{_hp_condition(m, is_own=False)}')

    # Field conditions (weather, terrain, Trick Room, Tailwind, screens).
    fc = snapshot.field_conditions
    if fc is not None:
        def _fc_val(attr):
            obj = getattr(fc, attr, None)
            if obj is None:
                return None
            if hasattr(obj, 'known'):
                return obj.value if obj.known else None
            return getattr(obj, 'name', obj)

        w_raw = _fc_val('weather')
        if w_raw:
            w = _WEATHER_MAP.get(to_id(str(w_raw)))
            if w:
                lines.append(f'|-weather|{w}')
        t_raw = _fc_val('terrain')
        if t_raw:
            t = _TERRAIN_MAP.get(to_id(str(t_raw)))
            if t:
                lines.append(f'|-fieldstart|move: {t}')
        if _fc_val('trick_room'):
            lines.append('|-fieldstart|move: Trick Room')
        for side_key, p_tag in (('us', 'p1'), ('them', 'p2')):
            sc = fc.sides.get(side_key) if hasattr(fc, 'sides') and isinstance(fc.sides, dict) else None
            if sc is not None:
                for attr, label in (('tailwind', 'move: Tailwind'), ('reflect', 'Reflect'),
                                    ('light_screen', 'move: Light Screen'), ('aurora_veil', 'move: Aurora Veil')):
                    cond = getattr(sc, attr, None)
                    active_flag = (cond.value if getattr(cond, 'known', False) else False) if hasattr(cond, 'known') else bool(cond)
                    if active_flag:
                        lines.append(f'|-sidestart|{p_tag}: {side_key}|{label}')

    turn_num = int(snapshot.turn.value) if (snapshot.turn.known and snapshot.turn.value) else 1
    lines.append(f'|turn|{max(1, turn_num)}')

    side_pokemon = [
        _side_pokemon_entry(m, is_active=(m in own_actives))
        for m in own_ordered[:6]
        if _species_name(m)
    ]
    packed = _pack_own_team(own_ordered)

    if snapshot.phase == Phase.FORCE_SWITCH:
        repl = set(snapshot.replacement_slots)
        force_flags = [
            ('A' in repl) or (own_actives[0] is None) or (own_actives[0].fainted.known and own_actives[0].fainted.value is True),
            ('B' in repl) or (own_actives[1] is None) or (own_actives[1].fainted.known and own_actives[1].fainted.value is True),
        ]
        if not any(force_flags):
            force_flags[0] = True
        live_bench = [m for m in own_bench if not (m.fainted.known and m.fainted.value is True)]
        if not live_bench:
            return None, None, None, 'no_live_bench_for_force_switch'
        req = {
            'forceSwitch': force_flags,
            'side': {'name': 'us', 'id': 'p1', 'pokemon': side_pokemon},
            'rqid': max(1, int(snapshot.sequence or 1)),
        }
        return lines, req, packed, uncertainty

    # Move / turn decision phase.
    active_entries = []
    mega_used = 'us' in snapshot.mega_used_sides
    has_any_moves = False
    for m in own_actives:
        if m is None or (m.fainted.known and m.fainted.value is True):
            continue
        can_mega = (not mega_used) and bool(m.mega_capable.known and m.mega_capable.value) and not bool(
            m.mega_evolved.known and m.mega_evolved.value
        )
        entry = _active_move_slot(m, dex, can_mega=can_mega)
        if entry['moves']:
            has_any_moves = True
        else:
            entry['moves'] = [{'move': 'Struggle', 'id': 'struggle', 'pp': 1, 'maxpp': 1, 'target': 'randomNormal', 'disabled': False}]
        active_entries.append(entry)
    if not has_any_moves:
        return None, None, None, 'missing_own_moves'

    req = {
        'active': active_entries,
        'side': {'name': 'us', 'id': 'p1', 'pokemon': side_pokemon},
        'rqid': max(1, int(snapshot.sequence or 1)),
    }
    return lines, req, packed, uncertainty


class ChampionsSlotV2ShadowAdapter:
    """Opt-in, read-only shadow adapter driving the confirmed Milestone 6 NativeSlotPolicyV2 artifact."""

    def __init__(self, release_manifest: Path = DEFAULT_RELEASE, *, dex=None, greedy: bool = True, seed: int = 1):
        self.manifest_path = Path(release_manifest)
        self.manifest = archive.strict_json(self.manifest_path)
        require(self.manifest['confirmed'] is True, 'Shadow adapter requires a Milestone 6 confirmed release')
        ckpt_path = archive.checked(self.manifest['checkpoint'])
        cfg = archive.strict_json(archive.checked(self.manifest['inference_config']))
        self.dex = dex
        self.greedy = greedy
        self.device = cfg['device']

        pk = load_pikapro()
        from pikapro.rl import VecEnv, action_table

        corpus_train = json.loads((ROOT / 'tmp/selfplay-p1b-build-05/corpus-train.json').read_text(encoding='utf-8'))['teams']
        probe = VecEnv(FORMAT, n=1, teams=((corpus_train[0]['packed_team'], corpus_train[1]['packed_team']),),
                       threads=1, masks='joint', opponent='external')
        self.layout = SlotObservation.from_columns(probe.observation['columns'])
        slot_size = pk.ActionSpace(FORMAT).slot_size
        del probe

        self.model = NativeSlotPolicyV2(
            self.layout, action_table(FORMAT), slot_size,
            width=cfg['width'], cond_dim=cfg['cond_dim'],
        ).to(self.device).eval()
        loaded = torch.load(ckpt_path, weights_only=True, map_location='cpu')
        self.model.load_state_dict(loaded['model'], strict=True)
        self.rng = torch.Generator(device=self.device).manual_seed(seed)

    def recommend(self, snapshot: BattleSnapshot) -> ShadowRecommendation:
        from pikapro.rl import ChannelSession

        t0 = time.perf_counter()
        own_act = tuple(_species_name(m) or '' for m in snapshot.actives_for('us'))
        foe_act = tuple(_species_name(m) or '' for m in snapshot.actives_for('them'))
        turn_val = int(snapshot.turn.value) if (snapshot.turn.known and snapshot.turn.value is not None) else None

        built = _build_channel_inputs(snapshot, self.dex)
        if built[0] is None:
            return ShadowRecommendation(
                sequence=snapshot.sequence, turn=turn_val, phase=snapshot.phase.value,
                command=None, value=None, log_prob=None, latency_ms=1000.0 * (time.perf_counter() - t0),
                fallback_reason=built[3], own_actives=own_act, foe_actives=foe_act, uncertainty={},
            )

        lines, req, packed, uncertainty = built
        session = ChannelSession(REGULATION.doubles_format, masks='joint', username='us', team=packed)
        session.feed_many(lines)
        session.feed('|request|' + json.dumps(req, separators=(',', ':')))
        if not session.needs_action or session.error:
            return ShadowRecommendation(
                sequence=snapshot.sequence, turn=turn_val, phase=snapshot.phase.value,
                command=None, value=None, log_prob=None, latency_ms=1000.0 * (time.perf_counter() - t0),
                fallback_reason=f'channel_error:{session.error or "no_action"}',
                own_actives=own_act, foe_actives=foe_act, uncertainty=uncertainty,
            )

        obs = self.layout.encode(session.obs, session.view)
        mask = session.mask.copy()
        if req.get('forceSwitch'):
            space = session.view.space
            double_pass = space.joint_index([space.pass_index, space.pass_index])
            if mask[double_pass] and int(mask.sum()) > 1:
                mask[double_pass] = False
        if not mask.any():
            return ShadowRecommendation(
                sequence=snapshot.sequence, turn=turn_val, phase=snapshot.phase.value,
                command=None, value=None, log_prob=None, latency_ms=1000.0 * (time.perf_counter() - t0),
                fallback_reason='empty_legal_mask',
                own_actives=own_act, foe_actives=foe_act, uncertainty=uncertainty,
            )

        with torch.no_grad():
            logs, val = self.model(
                torch.as_tensor(obs[None, :], device=self.device),
                torch.as_tensor(mask[None, :], device=self.device),
            )
            if self.greedy:
                action = int(logs[0].argmax())
            else:
                action = int(torch.multinomial(logs[0].exp(), 1, generator=self.rng))

        cmd = session.choice(action)
        return ShadowRecommendation(
            sequence=snapshot.sequence,
            turn=turn_val,
            phase=snapshot.phase.value,
            command=cmd,
            value=float(val[0]),
            log_prob=float(logs[0, action]),
            latency_ms=1000.0 * (time.perf_counter() - t0),
            fallback_reason=None,
            own_actives=own_act,
            foe_actives=foe_act,
            uncertainty=uncertainty,
        )
