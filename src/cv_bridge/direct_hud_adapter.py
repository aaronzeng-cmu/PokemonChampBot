"""Fail-closed experimental HUD observations; no production BattleState updates.

Ownership is the validated HUD collection relationship. Collection indices are
not promoted to battle positions, and a display flag is not proof of visibility.
"""
from __future__ import annotations

from copy import deepcopy
import re

from src.cv_bridge.direct_text import plain_text

# Same order as player-owned PokemonData type ids. Battle Info icons are UI
# evidence, not opponent PokemonData internals.
_POKE_TYPE_NAMES = (
    'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug',
    'ghost', 'steel', 'fire', 'water', 'grass', 'electric', 'psychic',
    'ice', 'dragon', 'dark', 'fairy',
)


def _label(labels: dict, key: str) -> str:
    value = labels.get(key)
    if not isinstance(value, dict) or not isinstance(value.get('text'), str):
        raise ValueError('Missing label ' + key)
    text = plain_text(value['text'])
    if len(text) > 256:
        raise ValueError('Oversized label')
    return text


def _number(text: str, suffix: str = '', prefix: str = '') -> int:
    match = re.fullmatch(re.escape(prefix) + r'([0-9]{1,4})' + re.escape(suffix), text)
    if not match:
        raise ValueError('Invalid numeric label')
    return int(match[1])


def normalize_snapshot(payload: dict) -> list[dict]:
    """Return candidate values only for displayed, settled, owned HUD items."""
    if payload.get('visibility') != 'display_flag_only' or payload.get('slotMapping') != 'collection_index_unverified':
        raise ValueError('Unsupported observation provenance')
    items = payload.get('items')
    if not isinstance(items, list) or not 1 <= len(items) <= 4:
        raise ValueError('Invalid HUD item count')
    seen, identities, result = set(), set(), []
    for item in items:
        side, index = item.get('side'), item.get('collectionIndex')
        if side not in {'player', 'enemy'} or type(index) is not int or index not in {0, 1}:
            raise ValueError('Invalid HUD location')
        identity = (item.get('object'), item.get('cached'))
        if any(not isinstance(p, str) or not re.fullmatch(r'0x[0-9a-f]+', p) or int(p, 16) == 0 for p in identity):
            raise ValueError('Invalid HUD identity')
        if (side, index) in seen or identity in identities:
            raise ValueError('Duplicate HUD ownership')
        seen.add((side, index)); identities.add(identity)
        if type(item.get('displayFlag')) is not bool or type(item.get('hpAnimating')) is not bool:
            raise ValueError('Invalid HUD flags')
        pokemon_object = item.get('pokemonObject')
        if side == 'enemy' and pokemon_object not in (None,):
            raise ValueError('Enemy HUD pokemon reference captured')
        if pokemon_object is not None and (
                not isinstance(pokemon_object, str) or not re.fullmatch(r'0x[0-9a-f]+', pokemon_object)
                or int(pokemon_object, 16) == 0):
            raise ValueError('Invalid HUD pokemon identity')
        row = {'side': side, 'hud_index': index, 'object': identity[0], 'cached': identity[1],
               'name': None, 'hp': None, 'max_hp': None, 'hp_percent': None,
               'pokemon_object_candidate': pokemon_object if side == 'player' else None,
               'visibility': 'unverified', 'battle_slot': None, 'state_authority': False}
        if not item['displayFlag']:
            row['status'] = 'hidden'
        elif item['hpAnimating']:
            row['status'] = 'hp_animating'
        else:
            labels = item.get('labels')
            if not isinstance(labels, dict):
                raise ValueError('Missing labels')
            name = _label(labels, 'Name')
            if not name or '<' in name or '>' in name:
                raise ValueError('Invalid name label')
            row['name'] = name
            if side == 'player':
                hp = _number(_label(labels, 'CurrentHitPoint'))
                maximum_text = _label(labels, 'MaxHitPoint')
                maximum = _number(maximum_text, prefix='/' if maximum_text.startswith('/') else '')
                if not 0 <= hp <= maximum or not 1 <= maximum <= 9999:
                    raise ValueError('HP outside bounds')
                row.update(hp=hp, max_hp=maximum)
            else:
                rate = _label(labels, 'CurrentHitRate')
                percent = _number(rate, suffix='%' if rate.endswith('%') else '')
                if not 0 <= percent <= 100:
                    raise ValueError('HP percentage outside bounds')
                row['hp_percent'] = percent
            row['status'] = 'candidate'
        result.append(row)
    return result


def types_from_icon_ids(type_ids) -> list[str] | None:
    """Map PokeTypeIcon integer ids. Unknown or empty ids stay missing."""

    if not isinstance(type_ids, (list, tuple)):
        return None
    names: list[str] = []
    for raw in type_ids[:2]:
        if type(raw) is not int or not 0 <= raw < len(_POKE_TYPE_NAMES):
            continue
        name = _POKE_TYPE_NAMES[raw]
        if name not in names:
            names.append(name)
    return names or None


def normalize_battle_info(payload: dict) -> dict:
    """Text owned by the selected Battle Info panel; empty labels mean unknown."""
    if payload.get('visibility') != 'unverified' or type(payload.get('controllerActive')) is not bool:
        raise ValueError('Invalid Battle Info provenance')
    result = {'name': None, 'condition_text': None, 'ability_text': None, 'item_text': None,
              'types': None, 'status': 'inactive', 'visibility': 'unverified', 'state_authority': False}
    if not payload['controllerActive']:
        return result
    labels = payload.get('labels')
    if not isinstance(labels, dict):
        raise ValueError('Missing Battle Info labels')
    for source, target in [('Name', 'name'), ('_conditionText', 'condition_text'),
                           ('_abilityText', 'ability_text'), ('_itemText', 'item_text')]:
        if labels.get(source) is not None:
            result[target] = _label(labels, source) or None
    result['types'] = types_from_icon_ids(payload.get('typeIds'))
    result['status'] = 'candidate'
    return result


def normalize_battle_info_panels(payload: dict) -> list[dict]:
    """Preserve every owned panel; no assumption about which panel is visible."""
    if 'panels' not in payload:
        return [normalize_battle_info(payload)]
    panels = payload['panels']
    if not isinstance(panels, list) or not 1 <= len(panels) <= 16:
        raise ValueError('Invalid information panel count')
    result, seen = [], set()
    for panel in panels:
        index = panel.get('panelIndex')
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError('Invalid information panel index')
        seen.add(index)
        value = normalize_battle_info({
            **payload,
            'labels': panel.get('labels'),
            'typeIds': panel.get('typeIds'),
        })
        result.append({'panel_index': index, **value})
    return result


def species_hypothesis(display_name: str, pokedex: dict) -> dict | None:
    """Optional local-dex hypothesis. A nickname is not a confirmed species ID.

    Never select one ability or use base typing as authoritative current typing.
    The caller supplies its versioned local dex; no fetching occurs here.
    """
    key = re.sub(r'[^a-z0-9]', '', display_name.lower())
    record = pokedex.get(key)
    if not isinstance(record, dict):
        return None
    return {'basis': 'display_name_matches_local_dex', 'species_hypothesis': record.get('name', display_name),
            'base_type_candidates': list(record.get('types', [])),
            'possible_abilities': sorted(set(record.get('abilities', {}).values())),
            'current_types': None, 'current_ability': None, 'current_status': None,
            'state_authority': False, 'limitation': 'Nickname, form, or battle effects can invalidate this hypothesis'}


class HudEvidenceAdapter:
    """One adapter per journal. Gaps poison the session; stale data expires."""
    def __init__(self, max_age_ns: int = 1_500_000_000):
        if type(max_age_ns) is not int or max_age_ns <= 0:
            raise ValueError('Invalid maximum age')
        self.max_age_ns = max_age_ns
        self.sequence = 0
        self.last_time = -1
        self.snapshot_time = None
        self.rows = []
        self.failed = False
        self.reason = 'no_snapshot'

    def consume(self, event: dict) -> None:
        sequence, timestamp = event.get('sequence'), event.get('host_monotonic_ns')
        if (type(sequence) is not int or sequence != self.sequence + 1 or
                type(timestamp) is not int or timestamp < 0 or timestamp < self.last_time):
            self.failed = True
            self.reason = 'journal_integrity_failure'
        if self.failed:
            self.rows = []
            self.snapshot_time = None
            return
        self.sequence, self.last_time = sequence, timestamp
        kind = event.get('kind')
        if kind in {'error', 'overflow', 'sequence_gap', 'agent_error', 'invalid_message', 'host_error', 'cleanup_error', 'storage_limit'}:
            self.failed = True
            self.reason = 'journal_integrity_failure'
        elif kind == 'hud_snapshot_candidate':
            try:
                self.rows = normalize_snapshot(event['payload'])
                self.snapshot_time, self.reason = timestamp, 'candidate'
            except (ValueError, TypeError, KeyError, AttributeError):
                self.rows, self.snapshot_time, self.reason = [], None, 'invalid_snapshot'
        elif kind in {'hud_unavailable', 'detached', 'finished', 'operator_stop', 'interrupted'}:
            self.rows, self.snapshot_time, self.reason = [], None, kind
        if self.failed:
            self.rows, self.snapshot_time = [], None

    def snapshot(self, now_ns: int) -> dict:
        reason = self.reason
        fresh = self.snapshot_time is not None and 0 <= now_ns - self.snapshot_time <= self.max_age_ns
        if self.snapshot_time is not None and not fresh:
            reason = 'stale'
        return {'status': reason, 'items': deepcopy(self.rows) if fresh and not self.failed else [],
                'source_time_ns': self.snapshot_time, 'state_authority': False, 'command_ready': None}
