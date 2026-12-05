"""Memory observation packets for migration/shadow review, never controller input."""
from copy import deepcopy
import re
import math
from src.cv_bridge.direct_hud_adapter import HudEvidenceAdapter, normalize_battle_info_panels
from src.cv_bridge.direct_legality import legality_snapshot
from src.cv_bridge.direct_mdid import ability_name_candidate, item_name_candidate
from src.cv_bridge.direct_field_review import remaining_turns_candidate
from src.cv_bridge.direct_world_root import migrate_legacy_reason, sticky_world_unavailable


POKEMON_TYPE_NAMES = (
    'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug',
    'ghost', 'steel', 'fire', 'water', 'grass', 'electric', 'psychic',
    'ice', 'dragon', 'dark', 'fairy',
)
MOVE_TARGET_NAMES = {
    0: 'none', 1: 'selected_other_single', 2: 'selected_friend_side_single',
    3: 'selected_friend_single', 4: 'selected_opponent_single', 5: 'other_all',
    6: 'opponent_all', 7: 'friend_all', 8: 'oneself', 9: 'all',
    10: 'opponent_random', 11: 'field', 12: 'opponent_side',
    13: 'friend_side', 14: 'metronome', 15: 'friend_not_self',
}
STAT_LABELS = ('attack', 'defense', 'special_attack', 'special_defense',
               'speed', 'accuracy', 'evasion')
POPUP_SIDE_BY_REVIEWED_COLLECTION_INDEX = {0: 'player', 2: 'opponent'}
# Screen-reviewed in native-v4 session 20260912_143440_6b7253ba during
# _changeTiming=2.  Frame 409 visibly offers Switch in for the code-1 Farigiraf
# row; the same stable native array maps codes 2/3/5 to unbrought, fainted, and
# currently active rows.  This is not a complete enum and never makes a command
# ready by itself.
REVIEWED_TIMED_SWITCH_ERROR_CODES = {
    1: ('legal_bench', True),
    2: ('unbrought', False),
    3: ('fainted', False),
    5: ('currently_active', False),
}
REVIEWED_CHANGE_TIMING_CODES = {0: 'voluntary', 2: 'forced_replacement'}
REVIEWED_TEAM_CONTEXT_MENU_LABELS = {2: 'switch_in_cancel'}
# Player-owned PokemonData status values with screenshot/subtitle-backed meanings.
# Zero was reviewed on ordinary no-status summaries.  Native-v4 session
# 20260913_135429_9886782d maps code 4 to regular poison twice: Incineroar and
# Milotic change from 0 to 4 immediately before their respective "was poisoned"
# subtitles, and frames 645/659 visibly show Milotic's poison icon/Poisoned text.
# Session 20260913_222929_da6b9ca2 then maps code 1 to paralysis (Rillaboom Team
# Screen plus Battle Screen "Paralyzed"), code 3 to burn (Kingambit Team Screen
# plus Battle Screen "Burned"), and code 6 to sleep (Golisopod Team Screen plus
# Battle Screen "Asleep").  Session 20260913_230154_ac4b01d4 maps code 2 to
# freeze (Incineroar Team Screen 244 plus "frozen solid" subtitles) and code 5
# to toxic (Milotic Team Screen 454 plus Battle Screen 462 "Badly Poisoned").
# Fainting is IsFainting/hp==0, not a StatusCondition code: fainted Incineroar
# keeps code 2.  Session 20260913_233552_ed40e55d reviews post-cure reset:
# Kingambit object 0x70a163f2e6c0 is code 6/slp on Team 109 and Battle Screen
# 118 Asleep, then code 0/none on Team 189 and Battle Screen 196 after
# "Kingambit woke up!".
# IL2CPP default-value bytes (Freeze=4, Poison=8) still disagree with these
# backing-field codes, so metadata names are never used to decode them.
REVIEWED_PLAYER_STATUS_CODES = {
    0: ('none', 'screen_reviewed_native_no_status'),
    1: ('par', 'screen_reviewed_native_v4_paralysis'),
    2: ('frz', 'screen_reviewed_native_v4_freeze'),
    3: ('brn', 'screen_reviewed_native_v4_burn'),
    4: ('psn', 'screen_reviewed_native_v4_regular_poison'),
    5: ('tox', 'screen_reviewed_native_v4_toxic'),
    6: ('slp', 'screen_reviewed_native_v4_sleep'),
}


def popup_candidate(text):
    """Preserve exact popup text; a name alone cannot resolve battle side or slot."""
    match = re.fullmatch(r"([^\n]{1,128})[’']s\n([^\n]{1,128})", text)
    if not match:
        return None
    return {'type': 'ability_item_popup', 'holder_text': match[1],
            'revealed_name': match[2], 'is_opponent': None, 'battle_slot': None,
            'activation_verified': False}


def _native_icon_integer(value, *, minimum, maximum):
    """Decode one bounded primitive without assigning enum semantics."""

    if not isinstance(value, dict):
        return None
    direct = value.get('value')
    if type(direct) is int:
        decoded = direct
    else:
        prefix = value.get('prefixHex')
        if (value.get('prefixBytes') != 4 or not isinstance(prefix, str) or
                not re.fullmatch(r'[0-9a-fA-F]{8}', prefix)):
            return None
        decoded = int.from_bytes(bytes.fromhex(prefix), 'little', signed=False)
    return decoded if minimum <= decoded <= maximum else None


def normalize_pokemon_icon_candidate(value):
    """Validate legacy candidate packets; the live popup path no longer emits these."""

    if (not isinstance(value, dict) or value.get('stateAuthority') is not False or
            value.get('evidenceBasis') != 'subannounceitem_inline_pokemonicon_twice_equal'):
        return None
    species_no = _native_icon_integer(value.get('number'), minimum=0, maximum=2048)
    form_id = _native_icon_integer(value.get('form'), minimum=0, maximum=255)
    gender_code = _native_icon_integer(value.get('gender'), minimum=0, maximum=15)
    shiny_value = value.get('shiny')
    is_shiny = shiny_value.get('value') if isinstance(shiny_value, dict) else None
    if species_no is None or form_id is None or gender_code is None or type(is_shiny) is not bool:
        return None
    return {
        'species_no_candidate': species_no,
        'form_id_candidate': form_id,
        'gender_code_candidate': gender_code,
        'is_shiny_candidate': is_shiny,
        'evidence_basis': value['evidenceBasis'],
        'semantic_mapping_reviewed': False,
        'identity_authority': False,
    }


def normalize_pokemon_icon_raw_candidate(value):
    """Validate legacy raw packets without assigning field layout."""

    if (not isinstance(value, dict) or value.get('stateAuthority') is not False or
            value.get('evidenceBasis') !=
            'subannounceitem_inline_pokemonicon_raw_twice_equal'):
        return None
    prefix_bytes = value.get('prefixBytes')
    prefix = value.get('prefixHex')
    if (type(prefix_bytes) is not int or not 4 <= prefix_bytes <= 16 or
            not isinstance(prefix, str) or
            not re.fullmatch(rf'[0-9a-fA-F]{{{prefix_bytes * 2}}}', prefix)):
        return None
    return {
        'raw_prefix_hex': prefix.lower(),
        'raw_prefix_bytes': prefix_bytes,
        'evidence_basis': value['evidenceBasis'],
        'field_layout_reviewed': False,
        'semantic_mapping_reviewed': False,
        'identity_authority': False,
    }


def _nonnegative_int(text):
    if isinstance(text, str) and re.fullmatch(r'/?\d{1,4}', text.strip()):
        return int(text.strip().lstrip('/'))
    return None


def reconcile_action_restriction(candidate, ui):
    """Bind feedback to one active native owner without making it persistent state."""
    if (not isinstance(candidate, dict) or candidate.get('type') != 'action_restriction' or
            candidate.get('reason') != 'choice_lock' or not isinstance(ui, dict) or
            ui.get('truncated')):
        return deepcopy(candidate)
    moves = ui.get('moves') or []
    owners = [move.get('owner') for move in moves]
    owner_objects = {owner.get('pokemon_object') for owner in owners if isinstance(owner, dict)}
    names = [move.get('name') for move in moves]
    allowed = candidate.get('allowed_move_name')
    if (not moves or len(owner_objects) != 1 or any(owner is None for owner in owners) or
            any(move.get('controller_active') is not True for move in moves) or
            any(not isinstance(name, str) or not name for name in names) or
            len(set(names)) != len(names) or names.count(allowed) != 1):
        return deepcopy(candidate)
    result = deepcopy(candidate)
    result['owner'] = deepcopy(owners[0])
    result['ownership'] = 'snapshot_native_reference'
    result['evidence_scope'] = 'same_active_move_menu_snapshot_only'
    result['persistent'] = False
    result['move_legality'] = [
        {'index': move.get('index'), 'name': move['name'],
         'legal': None if move['name'] == allowed else False,
         'reason': 'choice_lock_allowed_move_not_overall_legality'
                   if move['name'] == allowed else 'choice_lock'}
        for move in moves
    ]
    return result


class PopupEpisodeTracker:
    """Deduplicate heartbeat/fade samples without inventing repeated activations."""
    def __init__(self):
        self._items = {}

    @staticmethod
    def _text(value):
        return value.get('text') if isinstance(value, dict) and isinstance(value.get('text'), str) else ''

    def consume(self, payload, *, sequence, timestamp_ns):
        events = []
        for item in payload.get('items', []) if isinstance(payload, dict) else []:
            identity = item.get('object')
            description = self._text(item.get('description'))
            after = self._text(item.get('afterDescription'))
            candidates = [popup_candidate(text) for text in (description, after) if text]
            candidates = [candidate for candidate in candidates if candidate is not None]
            content = (description, after)
            playing = item.get('animationPlaying') is True
            animation_state = item.get('animationState')
            previous = self._items.get(identity)
            changed = previous is not None and previous['content'] != content
            rising = playing and (previous is None or not previous['playing'])
            # A changed, well-formed label entering animation is evidence for one
            # show episode. A later rising edge with the same retained label can be
            # the hide animation and is deliberately not a second activation.
            # Both reviewed native-v2 activations entered state 2 while their
            # banners were visibly on screen. If state is available, reject
            # other animation phases; legacy recordings did not capture it.
            show_state = animation_state is None or animation_state == 2
            if changed and rising and show_state and len(candidates) == 1:
                candidate = deepcopy(candidates[0])
                collection_index = item.get('collectionIndex')
                side_candidate = POPUP_SIDE_BY_REVIEWED_COLLECTION_INDEX.get(collection_index)
                candidate.update({'object': identity, 'collection_index': collection_index,
                    'journal_sequence': sequence, 'host_monotonic_ns': timestamp_ns,
                    'activation_candidate': True, 'activation_verified': False,
                    'animation_state_candidate': animation_state,
                    'lifecycle_basis': ('content_change_animation_rising_edge_and_state_2'
                        if animation_state is not None else
                        'content_change_and_animation_rising_edge'),
                    # Reviewed native-v2/v4 frames consistently render collection
                    # index 0 on the player's side and index 2 on the opponent's
                    # side. Preserve this as a candidate only: indices 1/3 and
                    # the actual doubles battle slot have not been observed.
                    'side_candidate': side_candidate,
                    'side_candidate_basis': ('screen_reviewed_popup_collection_index_0_2'
                        if side_candidate is not None else None),
                    'side': None, 'battle_slot': None})
                native_identity = normalize_pokemon_icon_candidate(item.get('pokemonIconCandidate'))
                if native_identity is not None:
                    candidate['native_identity_candidate'] = native_identity
                raw_identity = normalize_pokemon_icon_raw_candidate(
                    item.get('pokemonIconRawCandidate'))
                if raw_identity is not None:
                    candidate['native_identity_raw_candidate'] = raw_identity
                events.append(candidate)
            self._items[identity] = {'content': content, 'playing': playing,
                                     'animation_state': animation_state}
        return events


def graph_observations(graph):
    if not isinstance(graph.get('nodes'), list) or len(graph['nodes']) > 1536 or type(graph.get('truncated')) is not bool:
        raise ValueError('Invalid graph bounds')
    nodes = {n['object']: n for n in graph.get('nodes', [])}
    if len(nodes) != len(graph['nodes']):
        raise ValueError('Duplicate graph identity')

    def field(node, name):
        matches = [v for k, v in node.get('fields', {}).items() if k.rsplit('.', 1)[-1] == name]
        return matches[0] if len(matches) == 1 else {}

    def label(ref, visited=None):
        visited = set() if visited is None else visited
        obj = (ref or {}).get('object')
        if not obj or obj in visited or len(visited) > 12:
            return None
        visited.add(obj)
        node = nodes.get(obj, {})
        if node.get('unavailable'):
            return None
        text = node.get('text')
        if isinstance(text, dict):
            return text.get('text')
        if 'elements' in node:
            variants = [label(ref, visited.copy()) for ref in node['elements']]
            if not variants or any(v is None for v in variants):
                return None
            nonempty = set(variants) - {''}
            return next(iter(nonempty)) if len(nonempty) == 1 else ('' if not nonempty else None)
        # Legacy captures contain inspector wrapper chains; only follow known text paths.
        values = set()
        for name in ('_textInspector', '_msTextInspector', '_tmproUgui', '_tmpro'):
            value = label(field(node, name).get('reference'), visited.copy())
            if value is not None:
                values.add(value)
        return next(iter(values)) if len(values) == 1 else None

    root = graph.get('root') if isinstance(graph.get('root'), dict) else {}
    root_object = root.get('object')
    if not isinstance(root_object, str) or not re.fullmatch(r'0x[0-9a-f]+', root_object):
        root_object = None
    result = {'menus': [], 'moves': [], 'popups': [], 'targets': [], 'history': None,
              'native_pokemon': [], 'target_selection': None,
              'mega_selection': None, 'switch_selection': None, 'team_screen': None,
              'team_context_menu': None,
              'battle_info_state': None,
              'hud_player_pokemon_candidates': None,
              'field_effect_banner_candidate': None,
              'battle_info_effect_item_candidates': None,
              'snapshot_root': root_object, 'truncated': bool(graph.get('truncated')),
              'state_authority': False}
    for node in nodes.values():
        if node.get('unavailable'):
            continue
        kind = node.get('type', '').rsplit('.', 1)[-1]
        base = {'object': node['object'], 'visibility': 'unverified', 'owner': None}
        active = field(node, '<IsActiveController>k__BackingField').get('value')
        if type(active) is bool:
            animation_ref = (field(node, '_animModule').get('reference') or {}).get('object')
            animation = nodes.get(animation_ref, {})
            animation_playing = field(animation, '<IsPlayAnimation>k__BackingField').get('value')
            result['menus'].append({**base, 'type': kind, 'controller_active': active,
                'animation_playing_candidate': animation_playing
                if type(animation_playing) is bool and not animation.get('unavailable') else None})
        if kind == 'BattleMoveBtn':
            pp_text = label(field(node, 'CurrentPowerPoint').get('reference'))
            max_pp_text = label(field(node, 'MaxPowerPoint').get('reference'))
            pp, max_pp = _nonnegative_int(pp_text), _nonnegative_int(max_pp_text)
            pp_consistent = pp is not None and max_pp is not None and 0 <= pp <= max_pp
            result['moves'].append({**base, 'index': field(node, '_index').get('value'),
                'name': label(field(node, 'Name').get('reference')),
                'pp_text': pp_text, 'max_pp_text': max_pp_text,
                'pp': pp if pp_consistent else None,
                'max_pp': max_pp if pp_consistent else None,
                'game_legal': False if pp_consistent and pp == 0 else None,
                'legality_evidence': ['zero_pp'] if pp_consistent and pp == 0 else [],
                'enabled': None})
        if kind == 'SubAnnounceItem':
            icon_encoding = field(node, 'PokemonIcon')
            icon_prefix = icon_encoding.get('prefixHex')
            icon_raw_candidate = None
            if (icon_encoding.get('opaque') is True and
                    icon_encoding.get('prefixBytes') == 4 and
                    isinstance(icon_prefix, str) and
                    re.fullmatch(r'[0-9a-fA-F]{8}', icon_prefix)):
                icon_raw_candidate = {
                    'raw_prefix_hex': icon_prefix.lower(),
                    'raw_prefix_bytes': 4,
                    'evidence_basis': 'bounded_ui_graph_subannounceitem_pokemonicon_prefix',
                    'field_layout_reviewed': False,
                    'semantic_mapping_reviewed': False,
                    'identity_authority': False,
                }
            result['popups'].append({**base,
                'text': label(field(node, 'Description').get('reference')),
                'after_text': label(field(node, 'AfterDescription').get('reference')),
                'native_identity_raw_candidate': icon_raw_candidate,
                'side': None, 'activation': None,
                'holder_pokemon_object': None,
                'holder_join_basis': 'subannounceitem_has_no_pokemondata_field'})
        if kind == 'BattleTargetUiButton':
            result['targets'].append({**base,
                'index': field(node, '<TargetIndex>k__BackingField').get('value'),
                'name': label(field(node, '_pokeName').get('reference')),
                'move_name': label(field(node, '_moveName').get('reference')),
                'effectiveness_text': label(field(node, '_effectiveText').get('reference')),
                # TargetIndex is selection state, not a legality bit. In the
                # reviewed Blizzard screen every row held -1 while both opposing
                # targets were visibly valid, so individual legality stays unknown.
                'target_validity_candidate': None,
                'selectable_candidate': None, 'enabled': None})
    def ref(node, name):
        value = field(node, name).get('reference') or {}
        return value.get('object') if not value.get('unavailable') else None

    def unique_type(name):
        matches = [n for n in nodes.values() if n.get('type') == 'PKB.Battle.UserInterface.'+name
                   and not n.get('unavailable')]
        return matches[0] if len(matches) == 1 else {}

    def members(node, name):
        array = nodes.get(ref(node, name), {})
        if array.get('unavailable'):
            return []
        return [(entry or {}).get('object') for entry in array.get('elements', [])]

    def list_members(node, name):
        collection = nodes.get(ref(node, name), {})
        size = field(collection, '_size').get('value')
        array = nodes.get(ref(collection, '_items'), {})
        elements = array.get('elements', [])
        if type(size) is not int or not 0 <= size <= 256 or len(elements) < size:
            return []
        return [(entry or {}).get('object') for entry in elements[:size]]

    def collection_members(node, name):
        values = list_members(node, name)
        return values if values else members(node, name)

    def bounded_collection_members(node, name):
        """Return (objects, complete) for a bounded managed list or array."""

        collection = nodes.get(ref(node, name), {})
        if not collection or collection.get('unavailable'):
            return [], False
        if collection.get('type') == 'System.Collections.Generic.List`1':
            size = field(collection, '_size').get('value')
            array = nodes.get(ref(collection, '_items'), {})
            elements = array.get('elements')
            if (type(size) is not int or not 0 <= size <= 256 or
                    array.get('unavailable') or not isinstance(elements, list) or
                    len(elements) < size):
                return [], False
            return [(entry or {}).get('object') for entry in elements[:size]], True
        elements = collection.get('elements')
        if not isinstance(elements, list) or len(elements) > 256:
            return [], False
        return [(entry or {}).get('object') for entry in elements], True

    def raw_fields(node):
        values = {}
        for name, encoding in node.get('fields', {}).items():
            short = name.rsplit('.', 1)[-1]
            if short in values:
                return None
            values[short] = deepcopy(encoding)
        return values

    def encoded_u32(value):
        text = value.get('prefixHex') if isinstance(value, dict) else None
        if not isinstance(text, str) or not re.fullmatch(r'[0-9a-fA-F]{8}', text):
            return None
        return int.from_bytes(bytes.fromhex(text), 'little', signed=False)

    def encoded_i32(value):
        text = value.get('prefixHex') if isinstance(value, dict) else None
        if not isinstance(text, str) or not re.fullmatch(r'[0-9a-fA-F]{8}', text):
            return None
        return int.from_bytes(bytes.fromhex(text), 'little', signed=True)

    def encoded_u8(value):
        text = value.get('prefixHex') if isinstance(value, dict) else None
        if not isinstance(text, str) or not re.fullmatch(r'[0-9a-fA-F]{2}', text):
            return None
        return int(text, 16)

    def candidate_i32(value):
        direct = value.get('value') if isinstance(value, dict) else None
        return direct if type(direct) is int else encoded_i32(value)

    def type_name(type_id):
        return POKEMON_TYPE_NAMES[type_id] if type(type_id) is int and 0 <= type_id < len(POKEMON_TYPE_NAMES) else None

    def candidate_bool(node, name):
        value = field(node, name).get('value')
        return value if type(value) is bool else None

    def native_move(node):
        if node.get('unavailable') or node.get('type') != '.MoveSlotData':
            return None
        fields = raw_fields(node)
        if fields is None:
            return None
        slot = field(node, '<SlotIndex>k__BackingField').get('value')
        now_pp = field(node, '<NowPP>k__BackingField').get('value')
        max_pp = field(node, '<MaxPP>k__BackingField').get('value')
        move_id = field(node, '<MdId>k__BackingField').get('value')
        lock_flag = field(node, '<IsLock>k__BackingField').get('value')
        move_type_id = field(node, '_moveType').get('value')
        target_encoding = field(node, '<Target>k__BackingField')
        target_value = encoded_u32(target_encoding)
        target_code = target_value & 0xff if target_value is not None else None
        selection_values = None
        selection_list = nodes.get(ref(node, '<SelectPositionList>k__BackingField'), {})
        selection_size = field(selection_list, '_size').get('value')
        selection_array = nodes.get(ref(selection_list, '_items'), {})
        value_elements = selection_array.get('valueElements')
        if (type(selection_size) is int and 0 <= selection_size <= 32 and
                isinstance(value_elements, list) and len(value_elements) >= selection_size):
            selection_values = [encoded_u32(value) for value in value_elements[:selection_size]]
            if any(value is None for value in selection_values):
                selection_values = None
        selection_mask = None
        if (selection_values is not None and
                all(value >= 0 and value & ~0x36 == 0 for value in selection_values)):
            selection_mask = 0
            for value in selection_values:
                selection_mask |= value
        pp_valid = (type(now_pp) is int and type(max_pp) is int and
                    0 <= now_pp <= max_pp <= 999)
        return {'object': node['object'], 'slot_index': slot if type(slot) is int and 0 <= slot < 4 else None,
            'move_id': move_id if type(move_id) is int and move_id > 0 else None,
            'pp': now_pp if pp_valid else None, 'max_pp': max_pp if pp_valid else None,
            'lock_flag_candidate': lock_flag if type(lock_flag) is bool else None,
            'lock_semantics_verified': False,
            'target_code_candidate': target_code if target_code in MOVE_TARGET_NAMES else None,
            'target_scope_candidate': MOVE_TARGET_NAMES.get(target_code),
            'move_type_id_candidate': move_type_id if type_name(move_type_id) else None,
            'move_type_candidate': type_name(move_type_id),
            'selection_position_values_raw': selection_values,
            'selection_position_mask_candidate': selection_mask,
            # The two position groups swap between battles, so raw 0x06/0x30
            # cannot be assigned to player/opponent statically. They are joined
            # below only when this snapshot contains agreeing opponent-all and
            # oneself moves from the uniquely owned player roster.
            'selection_side_masks_candidate': None,
            'selection_side_mask_basis': None,
            'fields': fields, 'state_authority': False}

    def native_moves_for(pokemon_node):
        array = nodes.get(ref(pokemon_node, '_arrayMoveSlot'), {})
        rows = [native_move(nodes.get(obj, {})) for obj in members(pokemon_node, '_arrayMoveSlot')]
        rows = [row for row in rows if row is not None]
        slots = [row['slot_index'] for row in rows]
        if array.get('unavailable') or len(rows) != 4 or sorted(slots) != [0, 1, 2, 3]:
            return []
        return sorted(rows, key=lambda row: row['slot_index'])

    # Native reference matches, never name-only guesses. Keep these snapshot-local:
    # addresses can be reused after scene changes and collection order is not a slot.
    own_team = {}
    team = unique_type('ChangePokemonManager')
    plate_rows = []
    for obj in members(team, '_playerPokePlates'):
        plate = nodes.get(obj, {})
        if plate.get('unavailable') or plate.get('type') != 'PKB.Battle.UserInterface.PlayerPokePlate':
            continue
        pokemon = ref(plate, '<BattlePokemon>k__BackingField')
        name = label(field(plate, 'Name').get('reference'))
        index = field(plate, '<Index>k__BackingField').get('value')
        pokemon_node = nodes.get(pokemon, {})
        group_index = field(pokemon_node, '<GroupIndex>k__BackingField').get('value')
        selection_order = field(pokemon_node, '<SelectionOrder>k__BackingField').get('value')
        if pokemon and name and type(index) is int and 0 <= index < 6:
            plate_rows.append((pokemon, name, index,
                group_index if type(group_index) is int and 0 <= group_index < 6 else None,
                selection_order if type(selection_order) is int and -1 <= selection_order < 6
                    else None))
    group_indices = [row[3] for row in plate_rows if row[3] is not None]
    for pokemon, name, plate_index, group_index, selection_order in plate_rows:
        canonical_index = (group_index if group_index is not None and
                           group_indices.count(group_index) == 1 else None)
        own_team.setdefault(pokemon, []).append({'pokemon_object': pokemon,
            'name': name, 'team_index': canonical_index, 'side': 'player',
            'plate_index_candidate': plate_index,
            'group_index_candidate': group_index,
            'selection_order_candidate': selection_order,
            'identity_scope': 'snapshot_only',
            'basis': ('native_menu_team_reference_match; canonical_team_index_from_'
                      'pokemon_group_index_screen_reviewed_native_v4'),
            'battle_slot': None, 'state_authority': False})
    manager = unique_type('BattleMoveBtnManager')
    pokemon = ref(manager, '_playerPoke')
    team_candidates = own_team.get(pokemon, [])
    top = unique_type('BattleTopManager')
    top_matches = pokemon is not None and ref(top, '<PlayerPoke>k__BackingField') == pokemon
    target_canvas = unique_type('BattleTargetUiCanvas')
    target_member_objects = members(target_canvas, '_battleTargetUiButtons')
    target_members = set(target_member_objects)
    target_active = field(target_canvas, '<IsActiveController>k__BackingField').get('value') is True
    target_pokemon = ref(target_canvas, '_pokemonData')
    target_candidates = []
    for target in nodes.values():
        if (target.get('object') not in target_members or target.get('unavailable') or
                target.get('type') != 'PKB.Battle.UserInterface.BattleTargetUiButton' or
                ref(target, '<BattlePokemon>k__BackingField') != pokemon):
            continue
        name = label(field(target, '_pokeName').get('reference'))
        if name:
            target_candidates.append({'pokemon_object': pokemon, 'name': name,
                'team_index': None, 'side': 'player', 'identity_scope': 'snapshot_only',
                'basis': 'native_top_move_target_reference_match', 'battle_slot': None,
                'state_authority': False})
    buttons = nodes.get(ref(manager, '_battleMoveButtons'), {})
    move_members = members(buttons, '_battleMoveBtns')
    active = field(manager, '<IsActiveController>k__BackingField').get('value') is True
    owner = None
    if len(team_candidates) == 1:
        owner = team_candidates[0]
        if target_candidates and (len(target_candidates) != 1 or
                                  target_candidates[0]['name'] != owner['name']):
            owner = None
    elif not team_candidates and top_matches and len(target_candidates) == 1:
        owner = target_candidates[0]
    # A truncated graph can hide a conflicting owner, so it cannot establish this join.
    if not active or result['truncated']:
        owner = None
    # The active target canvas array identifies both current player positions.
    # Screens review array indices 2/3 as the left/right player panels, which
    # are the existing tracker contract's slots a/b. Require both player button
    # Pokemon references, matching native labels, distinct identities, and the
    # canvas owner at _myselfIndex. Never use an inactive canvas: it retains the
    # previous selector after returning to a menu.
    target_self_index = field(target_canvas, '_myselfIndex').get('value')
    active_player_slots = None
    position_rows = []
    if (target_active and target_self_index in (2, 3) and len(target_member_objects) == 4
            and not result['truncated']):
        for position_index, player_slot in ((2, 'a'), (3, 'b')):
            button = nodes.get(target_member_objects[position_index], {})
            button_pokemon = ref(button, '<BattlePokemon>k__BackingField')
            identities = own_team.get(button_pokemon, [])
            button_name = label(field(button, '_pokeName').get('reference'))
            if (button.get('unavailable') or
                    button.get('type') != 'PKB.Battle.UserInterface.BattleTargetUiButton' or
                    len(identities) != 1 or button_name != identities[0]['name']):
                position_rows = []
                break
            position_rows.append((position_index, player_slot, button_pokemon, identities[0]))
    if (len(position_rows) == 2 and len({row[2] for row in position_rows}) == 2 and
            target_pokemon == position_rows[target_self_index - 2][2]):
        active_player_slots = {}
        for position_index, player_slot, _, identity in position_rows:
            identity['battle_position_index_candidate'] = position_index
            identity['battle_slot'] = player_slot
            identity['battle_slot_basis'] = (
                'active_target_button_array_position_screen_reviewed_native_v4')
            active_player_slots[player_slot] = deepcopy(identity)
    for move in result['moves']:
        if move['object'] in move_members:
            move['owner'] = deepcopy(owner)
            move['controller_active'] = active
    for target in result['targets']:
        target['controller_active'] = target_active
    result['ownership_basis'] = ('snapshot_native_references_across_menu_top_target_and_team; '
                                 'no persistent roster or battle-slot mapping')
    settled = {row['type']: row['controller_active'] is True and
               row.get('animation_playing_candidate') is False for row in result['menus']}
    change_overview = nodes.get(ref(team, '_changeOverView'), {})
    change_overview_open = candidate_bool(change_overview, '<IsOpen>k__BackingField')
    change_timing_code = encoded_i32(field(team, '_changeTiming'))
    player_poke_pos_code = encoded_i32(field(team, '<PlayerPokePos>k__BackingField'))
    consecutive_select = field(team, '_isConsecutiveSelect').get('value')
    overview_selected_candidates = own_team.get(ref(change_overview, '_pokemon'), [])
    overview_selected_pokemon = (deepcopy(overview_selected_candidates[0])
        if change_overview_open is True and len(overview_selected_candidates) == 1 else None)
    context_menu = nodes.get(ref(team, '_contextMenu'), {})
    if (not result['truncated'] and context_menu.get('type') == 'PKBUI.CommonUI.ContextMenu'
            and not context_menu.get('unavailable')):
        active_button_count = field(context_menu, '_activeButtonsCount').get('value')
        current_button_num = field(context_menu, '_currentButtonNum').get('value')
        input_enabled = field(context_menu, '_isInputEnabled').get('value')
        menu_label_code = candidate_i32(
            field(context_menu, '<currentContextMenuLabel>k__BackingField'))
        context_visible = (input_enabled is True and active_button_count == 2)
        selected_pokemon = None
        if context_visible and overview_selected_pokemon is not None:
            selected_pokemon = deepcopy(overview_selected_pokemon)
        result['team_context_menu'] = {
            'current_index_candidate': candidate_i32(field(context_menu, '_currentIndex')),
            'select_index_candidate': candidate_i32(
                field(context_menu, '<selectIndex>k__BackingField')),
            'menu_label_code_candidate': menu_label_code,
            'menu_kind_candidate': (REVIEWED_TEAM_CONTEXT_MENU_LABELS.get(menu_label_code)
                if context_visible else None),
            'active_button_count_candidate': (active_button_count
                if type(active_button_count) is int and 0 <= active_button_count <= 16 else None),
            'current_button_num_candidate': (current_button_num
                if type(current_button_num) is int and -1 <= current_button_num <= 16 else None),
            'input_enabled_candidate': input_enabled if type(input_enabled) is bool else None,
            'visible_candidate': context_visible,
            'change_timing_code_candidate': change_timing_code,
            'switch_kind_candidate': (REVIEWED_CHANGE_TIMING_CODES.get(change_timing_code)
                if context_visible else None),
            'timing_semantics_basis': ('screen_reviewed_force_frame_155_and_manual_frame_182'
                if context_visible and change_timing_code in REVIEWED_CHANGE_TIMING_CODES else None),
            'selected_pokemon': selected_pokemon,
            'selected_pokemon_basis': ('change_overview_pokemon_native_reference_'
                'screen_reviewed_across_reordered_team_rows'
                if selected_pokemon is not None else None),
            'choice_semantics_verified': False,
            'menu_semantics_verified': (context_visible and
                menu_label_code in REVIEWED_TEAM_CONTEXT_MENU_LABELS),
            'visibility': 'unverified',
            'state_authority': False,
        }
    if (settled.get('ChangePokemonManager') and not result['truncated'] and
            plate_rows and len(plate_rows) == len(own_team) and
            len(group_indices) == len(plate_rows) and
            len(set(group_indices)) == len(group_indices)):
        result['team_screen'] = {
            'options': [deepcopy(own_team[pokemon][0]) for pokemon, *_ in plate_rows],
            'overview_open_candidate': change_overview_open,
            'change_timing_code_candidate': change_timing_code,
            'player_poke_pos_code_candidate': player_poke_pos_code,
            'consecutive_select_candidate': (consecutive_select
                if type(consecutive_select) is bool else None),
            'selected_pokemon': overview_selected_pokemon,
            'selected_pokemon_basis': ('change_overview_pokemon_native_reference_'
                'screen_reviewed_across_reordered_team_rows'
                if overview_selected_pokemon is not None else None),
            'switch_capability': None,
            'visibility_basis': 'active_settled_change_pokemon_manager',
            'state_authority': False,
        }
    phase_pairs = [
        ('top', 'BattleTopManager'), ('move', 'BattleMoveBtnManager'),
        ('target', 'BattleTargetUiCanvas')]
    if change_overview_open is True:
        phase_pairs.append(('team_screen', 'ChangePokemonManager'))
    elif change_overview_open is False:
        phase_pairs.append(('switch', 'ChangePokemonManager'))
    phases = [name for name, kind in phase_pairs if settled.get(kind)]
    result['command_phase_candidate'] = phases[0] if len(phases) == 1 else None
    result['command_ready'] = False
    result['command_blockers'] = [
        'phase_visibility_unverified', 'complete_game_legality_unavailable',
        'target_slot_mapping_unavailable', 'input_acknowledgement_unavailable']

    # Mega UI ownership is accepted only when both native back-references close:
    # manager -> button -> processor -> button and processor -> active Pokemon.
    # Widget flags and PokemonData flags remain candidates, never authorization.
    special = nodes.get(ref(manager, '_specialBtnManager'), {})
    mega_button_object = ref(special, '_megaBtn')
    mega_button = nodes.get(mega_button_object, {})
    mega_processor = nodes.get(ref(mega_button, '<Select>k__BackingField'), {})
    mega_joined = (mega_button_object and pokemon and
                   mega_button.get('type') == 'PKB.Battle.UserInterface.SpecialBtn_Mega' and
                   mega_processor.get('type') == '.MegaSelectProcessor' and
                   ref(mega_processor, '_button') == mega_button_object and
                   ref(mega_processor, '_pokemon') == pokemon and
                   not any(node.get('unavailable') for node in
                           (manager, special, mega_button, mega_processor, nodes.get(pokemon, {}))))
    if active and mega_joined and not result['truncated']:
        pokemon_node = nodes.get(pokemon, {})
        result['mega_selection'] = {
            'owner': deepcopy(owner),
            'special_active_candidate': candidate_bool(special, '<IsActive>k__BackingField'),
            'switch_on_candidate': candidate_bool(mega_button, '<IsSwitchOn>k__BackingField'),
            'interactable_candidate': candidate_bool(mega_processor, '_isInteractable'),
            'can_mega_candidate': candidate_bool(pokemon_node, '<CanMega>k__BackingField'),
            'mega_lock_candidate': candidate_bool(pokemon_node, '<IsMegaLock>k__BackingField'),
            'game_legal': None,
            'ownership_basis': 'manager_button_processor_and_active_pokemon_native_backrefs',
            'state_authority': False,
        }

    # Switch error codes are native enum candidates indexed by PokemonData.GroupIndex,
    # not by the visible player-plate order.  The distinction matters because the
    # plate order follows the current battle selection order.  This alignment was
    # screen-reviewed against a native-v4 six-plate recording.  Enum meanings and
    # The four values observed at _changeTiming=2 have screen-reviewed semantics,
    # but the enum remains incomplete and no code makes a command ready.
    switch_active = field(team, '<IsActiveController>k__BackingField').get('value') is True
    plate_objects = members(team, '_playerPokePlates')
    error_array = nodes.get(ref(team, '_selectErrorCodes'), {})
    error_elements = error_array.get('valueElements')
    error_codes = ([encoded_u8(value) for value in error_elements]
                   if isinstance(error_elements, list) else None)
    if (error_codes is not None and any(value is None for value in error_codes)):
        error_codes = None
    reviewed_timed_semantics = (
        graph.get('capturePolicy') == 'focused_ui_native_v4' and
        change_timing_code == 2)
    if (switch_active and change_overview_open is False and not result['truncated'] and error_codes is not None and
            len(error_codes) == len(plate_objects) and 0 < len(plate_objects) <= 6):
        rows = []
        complete = True
        seen_group_indices = set()
        for index, plate_object in enumerate(plate_objects):
            plate = nodes.get(plate_object, {})
            plate_pokemon = ref(plate, '<BattlePokemon>k__BackingField')
            pokemon_node = nodes.get(plate_pokemon, {})
            group_index = field(pokemon_node, '<GroupIndex>k__BackingField').get('value')
            processor = nodes.get(ref(plate, '<Select>k__BackingField'), {})
            identities = own_team.get(plate_pokemon, [])
            joined = (plate.get('type') == 'PKB.Battle.UserInterface.PlayerPokePlate' and
                      processor.get('type') == '.PokePlateSelectProcessor' and
                      ref(processor, '_button') == plate_object and
                      ref(processor, '_pokemon') == plate_pokemon and
                      type(group_index) is int and 0 <= group_index < len(error_codes) and
                      group_index not in seen_group_indices and
                      len(identities) == 1 and not plate.get('unavailable') and
                      not processor.get('unavailable') and not pokemon_node.get('unavailable'))
            if not joined:
                complete = False
                break
            seen_group_indices.add(group_index)
            error_code = error_codes[group_index]
            reviewed_semantic = (REVIEWED_TIMED_SWITCH_ERROR_CODES.get(error_code)
                                 if reviewed_timed_semantics else None)
            rows.append({'plate_index': index, 'owner': deepcopy(identities[0]),
                         'group_index': group_index,
                         'select_error_code_candidate': error_code,
                         'select_error_semantic_candidate': (
                             reviewed_semantic[0] if reviewed_semantic else None),
                         'interactable_candidate': candidate_bool(processor, '_isInteractable'),
                         'game_legal': reviewed_semantic[1] if reviewed_semantic else None,
                         'legality_evidence': (
                             ['screen_reviewed_native_v4_timed_replacement_error_code']
                             if reviewed_semantic else []),
                         'state_authority': False})
        if complete and len(seen_group_indices) == len(plate_objects):
            result['switch_selection'] = {
                'options': rows,
                'order_basis': ('visible_native_player_plate_array; error code joined by '
                                'PokemonData.GroupIndex_screen_reviewed_native_v4'),
                'change_timing_code_candidate': change_timing_code,
                'player_poke_pos_code_candidate': player_poke_pos_code,
                'reviewed_error_codes': (sorted(REVIEWED_TIMED_SWITCH_ERROR_CODES)
                                         if reviewed_timed_semantics else []),
                'error_code_semantics_verified': False,
                'error_code_semantics_scope': (
                    'screen_reviewed_codes_only_at_change_timing_2'
                    if reviewed_timed_semantics else None),
                'state_authority': False,
            }
    history_manager = unique_type('BattleHistoryManager')
    history_scroll = nodes.get(ref(history_manager, '_battleHistoryScrollCtr'), {})
    history_container = unique_type('HistoryContainer')
    persistent_objects, persistent_complete = bounded_collection_members(
        history_container, '_historyData'
    )
    history_data_objects, history_complete = persistent_objects, persistent_complete
    history_basis = 'persistent_history_container' if history_complete else None
    fallback_objects, fallback_complete = [], False
    if not history_complete:
        fallback_objects, fallback_complete = bounded_collection_members(
            history_scroll, '_dataList'
        )
        history_data_objects, history_complete = fallback_objects, fallback_complete
        history_basis = 'native_data_list' if history_complete else None

    def collection_capture_diagnostic(owner, name, objects, complete):
        encoding = field(owner, name)
        reference = encoding.get('reference') if isinstance(encoding, dict) else None
        reference = reference if isinstance(reference, dict) else {}
        collection = nodes.get(reference.get('object'), {})
        if not owner:
            status = 'owner_unavailable'
        elif not encoding:
            status = 'field_not_captured'
        elif reference.get('unavailable'):
            status = 'reference_unavailable'
        elif not reference.get('object'):
            status = 'null_reference'
        elif not collection:
            status = 'referenced_node_missing'
        elif collection.get('unavailable'):
            status = 'collection_unavailable'
        elif complete:
            status = 'complete'
        elif collection.get('type') == 'System.Collections.Generic.Dictionary`2':
            status = 'dictionary_entries_opaque'
        else:
            status = 'collection_shape_invalid'
        dictionary_count = field(collection, '_count').get('value')
        dictionary_free_count = field(collection, '_freeCount').get('value')
        entries_reference = field(collection, '_entries').get('reference')
        entries_reference = entries_reference if isinstance(entries_reference, dict) else {}
        dictionary_active_count = None
        if (type(dictionary_count) is int and type(dictionary_free_count) is int and
                0 <= dictionary_free_count <= dictionary_count <= 256):
            dictionary_active_count = dictionary_count - dictionary_free_count
        return {
            'status': status,
            'reference_type_candidate': reference.get('type'),
            'reference_opaque_candidate': (
                reference.get('opaque') if type(reference.get('opaque')) is bool else None),
            'reference_unavailable_reason': (
                str(reference.get('unavailable'))[:256]
                if reference.get('unavailable') else None),
            'collection_type_candidate': collection.get('type'),
            'size_candidate': field(collection, '_size').get('value'),
            'member_count_candidate': len(objects) if complete else None,
            'member_type_candidates': sorted({
                nodes.get(object_id, {}).get('type')
                for object_id in objects
                if isinstance(nodes.get(object_id, {}).get('type'), str)
            })[:16],
            'dictionary_count_candidate': (
                dictionary_count if type(dictionary_count) is int else None),
            'dictionary_free_count_candidate': (
                dictionary_free_count if type(dictionary_free_count) is int else None),
            'dictionary_active_count_candidate': dictionary_active_count,
            'dictionary_entries_type_candidate': entries_reference.get('type'),
            'dictionary_entries_opaque_candidate': (
                entries_reference.get('opaque')
                if type(entries_reference.get('opaque')) is bool else None),
        }

    history_capture_diagnostic = {
        'persistent': collection_capture_diagnostic(
            history_container, '_historyData', persistent_objects, persistent_complete),
        'visible_fallback': collection_capture_diagnostic(
            history_scroll, '_dataList', fallback_objects, fallback_complete),
    }
    history_entries = []
    for order, data_object in enumerate(history_data_objects):
        data = nodes.get(data_object, {})
        if data.get('unavailable') or data.get('type') != 'PKB.Battle.UserInterface.BattleHistoryData':
            history_complete = False
            break
        content_object = ref(data, '_historyContent')
        content = nodes.get(content_object, {})
        fields = raw_fields(content)
        if not content_object or content.get('unavailable') or fields is None:
            history_complete = False
            break
        player_side = field(content, '_playerSide').get('value')
        species_no = field(content, '_pokeNo').get('value')
        form_id = field(content, '_form').get('value')
        gender_code = field(content, '_gender').get('value')
        shiny_code = field(content, '_isShiny').get('value')
        subject = None
        if type(player_side) is bool and type(species_no) is int and species_no > 0:
            subject = {'side': 'player' if player_side else 'opponent',
                'species_no': species_no,
                'form_id': form_id if type(form_id) is int and form_id >= 0 else None,
                'gender_code': gender_code if type(gender_code) is int else None,
                'is_shiny': bool(shiny_code) if shiny_code in (0, 1) else None}
        before_hp = field(content, '_beforeHp').get('value')
        after_hp = field(content, '_afterHp').get('value')
        hp_percent_transition = None
        if (content.get('type') == 'PKB.Battle.UserInterface.HistoryContentHp' and
                type(before_hp) is int and type(after_hp) is int and
                0 <= before_hp <= 100 and 0 <= after_hp <= 100):
            hp_percent_transition = {'before': before_hp, 'after': after_hp,
                                     'basis': 'reviewed_visible_history_percent'}
        history_entries.append({'native_order': order, 'history_data_object': data_object,
            'content_object': content_object, 'content_type': content.get('type'),
            'subject_candidate': subject,
            'hp_percent_transition_candidate': hp_percent_transition,
            'event_type_code_candidate': encoded_i32(field(content, '_battleHistoryDataType')),
            'fields': fields, 'event_authority': False})
    if history_manager or history_container:
        result['history'] = {
            'selected_turn_candidate': field(history_manager, '_selectTurn').get('value'),
            'last_turn_number_candidate': field(history_container, '_lastTurnNumber').get('value'),
            'entries': history_entries if history_complete else None,
            'entries_complete_candidate': history_complete,
            'order_basis': history_basis if history_complete else None,
            'capture_diagnostic': {
                **history_capture_diagnostic,
                'entry_decode_complete': history_complete,
            },
            'visibility': 'unverified', 'event_authority': False,
        }
    player_pokemon_objects = {value for value in (
        pokemon, ref(top, '<PlayerPoke>k__BackingField'), ref(target_canvas, '_pokemonData'))
        if value}
    player_pokemon_objects.update(own_team)
    hud_manager = unique_type('HeadUpDisplayManager')
    enemy_hud_items = collection_members(hud_manager, '_enemyheadUpDisplayItems')
    player_hud_items = collection_members(hud_manager, '_playerheadUpDisplayItems')
    hud_player_rows = []
    hud_player_complete = (
        hud_manager and not result['truncated'] and not enemy_hud_items and
        1 <= len(player_hud_items) <= 2)
    if hud_player_complete:
        for hud_index, item_object in enumerate(player_hud_items):
            item = nodes.get(item_object, {})
            displayed = field(item, '<IsDisplay>k__BackingField').get('value')
            hp_animating = field(item, '_isPlaying').get('value')
            pokemon_object = ref(item, '_pokemon')
            identities = own_team.get(pokemon_object, [])
            if (item.get('unavailable') or
                    item.get('type') != 'PKB.Battle.UserInterface.HeadUpDisplayItem' or
                    displayed is not True or hp_animating is not False or not pokemon_object):
                hud_player_rows = []
                break
            hud_player_rows.append({
                'object': item_object, 'hud_index': hud_index,
                'pokemon_object': pokemon_object,
                'identity': deepcopy(identities[0]) if len(identities) == 1 else None,
                'battle_slot': None,
                'basis': ('player_hud_collection_only; hud_index_is_not_battle_slot'),
                'state_authority': False,
            })
            player_pokemon_objects.add(pokemon_object)
        if hud_player_rows:
            result['hud_player_pokemon_candidates'] = hud_player_rows
    for node in nodes.values():
        if (node.get('type') == '.PokemonData' and node.get('object') in player_pokemon_objects
                and not node.get('unavailable')):
            fields = raw_fields(node)
            if fields is not None:
                identities = own_team.get(node['object'], [])
                identity = deepcopy(identities[0]) if len(identities) == 1 else None
                now_hp = field(node, '<NowHPValue>k__BackingField').get('value')
                max_hp = field(node, '<MaxHp>k__BackingField').get('value')
                hp_valid = (type(now_hp) is int and type(max_hp) is int and
                            0 <= now_hp <= max_hp and max_hp > 0)
                ratio = field(node, '<RawHpRatio>k__BackingField').get('value')
                type_ids = [field(node, name).get('value') for name in (
                    '<PokemonType01>k__BackingField', '<PokemonType02>k__BackingField')]
                type_names = [type_name(value) for value in type_ids]
                status_code = encoded_u32(field(node, '<StatusCondition>k__BackingField'))
                reviewed_status = REVIEWED_PLAYER_STATUS_CODES.get(status_code)
                ability_md_id = candidate_i32(
                    field(node, '<AbilityMdId>k__BackingField'))
                last_ability_md_id = candidate_i32(
                    field(node, '<LastAbilityMdId>k__BackingField'))
                item_md_id = candidate_i32(
                    field(node, '<ItemMdId>k__BackingField'))
                typed = {
                    'hp': now_hp if hp_valid else None, 'max_hp': max_hp if hp_valid else None,
                    'hp_ratio_basis_points_candidate': ratio
                        if type(ratio) is int and 0 <= ratio <= 10000 else None,
                    'fainting': field(node, '<IsFainting>k__BackingField').get('value'),
                    'type_ids': type_ids if all(name is not None for name in type_names) else None,
                    'types': list(dict.fromkeys(type_names))
                        if all(name is not None for name in type_names) else None,
                    'status': reviewed_status[0] if reviewed_status else None,
                    'status_code_candidate': status_code,
                    'status_mapping_basis': reviewed_status[1] if reviewed_status else None,
                    'status_enum_complete': False,
                    'can_mega': field(node, '<CanMega>k__BackingField').get('value'),
                    'mega_locked': field(node, '<IsMegaLock>k__BackingField').get('value'),
                    'mega_mode': field(node, '<IsMegaMode>k__BackingField').get('value'),
                    'substitute': field(node, '<IsSubstitute>k__BackingField').get('value'),
                    'enter_field': field(node, 'IsEnterField').get('value'),
                    # Native Champions master-data IDs. Names require a separate
                    # reviewed table; loss/change semantics stay unpromoted.
                    'ability_md_id_candidate': ability_md_id,
                    'last_ability_md_id_candidate': last_ability_md_id,
                    'item_md_id_candidate': item_md_id,
                    # Reviewed table lookup only. Unknown IDs stay null. Names
                    # may reach the private tracker when ingest applies them.
                    'ability_name_candidate': ability_name_candidate(ability_md_id),
                    'last_ability_name_candidate': ability_name_candidate(
                        last_ability_md_id),
                    'item_name_candidate': item_name_candidate(item_md_id),
                    'stat_stages': {key: field(node, source).get('value') for key, source in (
                        ('attack', '<RankAtk>k__BackingField'), ('defense', '<RankDef>k__BackingField'),
                        ('special_attack', '<RankSpAtk>k__BackingField'),
                        ('special_defense', '<RankSpDef>k__BackingField'),
                        ('speed', '<RankSpd>k__BackingField'),
                        ('accuracy', '<RankAccuracy>k__BackingField'),
                        ('evasion', '<RankEvasion>k__BackingField'))},
                }
                result['native_pokemon'].append({'object': node['object'], 'identity': identity,
                    'current': typed, 'moves': native_moves_for(node), 'fields': fields,
                    'ownership_basis': 'player_only_ui_reference_allowlist',
                    'identity_scope': 'snapshot_only', 'state_authority': False})
    result['native_pokemon'].sort(key=lambda row: (
        row['identity'] is None, (row['identity'] or {}).get('team_index', 99), row['object']))

    # SelectPosition uses absolute battle-position groups. Which group belongs
    # to the local player can swap between battles (reviewed captures contain
    # both orientations). Establish it snapshot-locally from two independent
    # move-scope facts: opponent-all must select one complete two-position group,
    # and oneself must select one bit in the complementary group. Anything
    # incomplete or contradictory remains unknown.
    opponent_groups = set()
    player_groups = set()
    for pokemon_row in result['native_pokemon']:
        if pokemon_row.get('identity') is None:
            continue
        for native in pokemon_row['moves']:
            mask = native.get('selection_position_mask_candidate')
            scope = native.get('target_scope_candidate')
            if scope == 'opponent_all' and mask in (0x06, 0x30):
                opponent_groups.add(mask)
            elif scope == 'oneself' and mask in (0x02, 0x04, 0x10, 0x20):
                player_groups.add(0x06 if mask & 0x06 else 0x30)
    position_groups = None
    if (len(opponent_groups) == 1 and len(player_groups) == 1 and
            next(iter(opponent_groups)) ^ next(iter(player_groups)) == 0x36):
        position_groups = {'opponent': next(iter(opponent_groups)),
                           'player': next(iter(player_groups))}

    def assign_position_sides(native):
        mask = native.get('selection_position_mask_candidate')
        if position_groups is None or mask is None:
            return native
        native['selection_side_masks_candidate'] = {
            side: mask & group for side, group in position_groups.items()}
        native['selection_side_mask_basis'] = (
            'snapshot_consensus_from_owned_opponent_all_and_oneself_moves; '
            'within-side identity unresolved')
        return native

    for pokemon_row in result['native_pokemon']:
        for native in pokemon_row['moves']:
            assign_position_sides(native)

    active_native_moves = [assign_position_sides(row)
                           for row in native_moves_for(nodes.get(pokemon, {}))]
    active_native_by_slot = {row['slot_index']: row for row in active_native_moves}
    for move in result['moves']:
        native = active_native_by_slot.get(move.get('index'))
        if (move.get('owner') is not None and native is not None and
                native['pp'] == move.get('pp') and native['max_pp'] == move.get('max_pp')):
            move['native_move'] = deepcopy(native)
            move['native_consistency'] = 'owner_slot_and_pp_exact'

    target_move_object = ref(target_canvas, '_currentMove')
    target_move = assign_position_sides(native_move(nodes.get(target_move_object, {})) or {})
    if not target_move:
        target_move = None
    target_owner_candidates = own_team.get(target_pokemon, [])
    if (target_active and target_move is not None and target_pokemon and not result['truncated']):
        pokemon_moves = {row['object'] for row in native_moves_for(nodes.get(target_pokemon, {}))}
        if target_move_object in pokemon_moves:
            target_options = None
            # For the reviewed selected-other-single and selected-friend-single
            # UIs only, the four target
            # button positions have stable side/order semantics. Combine that
            # geometry with the snapshot-local SelectPosition orientation and
            # a non-null Pokemon reference plus non-empty label. TargetIndex is
            # deliberately excluded: reviewed empty panels can retain 0 and
            # valid Helping Hand panels can retain -1. This is bounded UI
            # selectability evidence, not complete game-rule legality.
            if (target_move.get('target_scope_candidate') in
                    ('selected_other_single', 'selected_friend_single')
                    and position_groups is not None and active_player_slots is not None
                    and type(target_move.get('selection_position_mask_candidate')) is int
                    and len(target_member_objects) == 4
                    and len(set(target_member_objects)) == 4):
                side_bits = {
                    side: [bit for bit in (0x02, 0x04, 0x10, 0x20) if group & bit]
                    for side, group in position_groups.items()}
                staged = []
                target_rows = {row['object']: row for row in result['targets']}
                if (len(target_rows) == 4 and
                        all(len(side_bits[side]) == 2 for side in ('opponent', 'player'))):
                    for position_index, object_id in enumerate(target_member_objects):
                        button = nodes.get(object_id, {})
                        row = target_rows.get(object_id)
                        if (row is None or button.get('unavailable') or
                                button.get('type') !=
                                'PKB.Battle.UserInterface.BattleTargetUiButton'):
                            staged = []
                            break
                        side = 'opponent' if position_index < 2 else 'player'
                        bit = side_bits[side][position_index % 2]
                        name = label(field(button, '_pokeName').get('reference'))
                        occupied = ref(button, '<BattlePokemon>k__BackingField') is not None and bool(name)
                        position_allowed = bool(
                            target_move['selection_position_mask_candidate'] & bit)
                        selectable = occupied and position_allowed
                        staged.append((row, {
                            'position_index_candidate': position_index,
                            'side_candidate': side,
                            'position_bit_candidate': bit,
                            'name': name or None,
                            'occupied_candidate': occupied,
                            'position_allowed_candidate': position_allowed,
                            'selectable_candidate': selectable,
                            'game_legal': None,
                            'basis': ('screen_reviewed_target_button_array_position_plus_'
                                      'snapshot_oriented_select_position_and_occupancy'),
                            'state_authority': False,
                        }))
                if len(staged) == 4:
                    target_options = []
                    for row, option in staged:
                        row.update({key: value for key, value in option.items()
                                    if key not in ('name', 'game_legal', 'basis',
                                                   'state_authority')})
                        row['selectability_basis'] = option['basis']
                        target_options.append(option)
            result['target_selection'] = {
                'owner': deepcopy(target_owner_candidates[0]) if len(target_owner_candidates) == 1 else None,
                'move': target_move, 'individual_target_legality': None,
                'individual_target_selectability_candidate': target_options,
                'active_player_slots': deepcopy(active_player_slots),
                'selectable_side_masks_candidate': deepcopy(
                    target_move.get('selection_side_masks_candidate')),
                'legality_gap': ('complete_game_target_legality_unavailable'
                    if target_options is not None else
                    'individual_opponent_and_ally_target_identity_unavailable'),
                'state_authority': False,
            }
    info_manager = unique_type('BattleInfomationManager')
    info_active = field(info_manager, '<IsActiveController>k__BackingField').get('value') is True
    if info_active and not result['truncated']:
        effect_list = nodes.get(ref(info_manager, '_battleInfomationEffects'), {})
        effect_pokemon = ref(effect_list, '_poke')
        effect_owner_candidates = own_team.get(effect_pokemon, [])
        description = label(field(effect_list, '_descText').get('reference'))
        multipliers = {}
        for obj in members(info_manager, '_battleInfomationBufs'):
            buffer = nodes.get(obj, {})
            code = encoded_u32(field(buffer, '_type'))
            rate_text = label(field(buffer, '_rateText').get('reference'))
            if code is None or not 0 <= code < len(STAT_LABELS) or not rate_text:
                continue
            if STAT_LABELS[code] in multipliers:
                multipliers = {}
                break
            multipliers[STAT_LABELS[code]] = rate_text
        result['battle_info_state'] = {
            'pokemon': deepcopy(effect_owner_candidates[0])
                if len(effect_owner_candidates) == 1 else None,
            'stat_multiplier_text': multipliers if len(multipliers) == len(STAT_LABELS) else None,
            'selected_effect_description_candidate': description or None,
            'selected_effect_title': None, 'selected_effect_turns': None,
            'visibility': 'unverified', 'state_authority': False,
        }
    announce = unique_type('SubAnnounceManager')
    info_sub = nodes.get(ref(announce, '_infomationSub'), {}) if announce else {}
    if not info_sub:
        info_sub = unique_type('InfomationSub')
    if (info_sub and not info_sub.get('unavailable') and not result['truncated'] and
            field(info_sub, '_isOpen').get('value') is True):
        world = field(info_sub, '_isWorldEffect').get('value')
        player_effect = field(info_sub, '_isPlayerEffect').get('value')
        enemy_effect = field(info_sub, '_isEnemyEffect').get('value')
        flags = (world, player_effect, enemy_effect)
        result['field_effect_banner_candidate'] = {
            'title': label(field(info_sub, '_titleText').get('reference')) or None,
            'turn_text': label(field(info_sub, '_turnText').get('reference')) or None,
            'world_effect_candidate': world if type(world) is bool else None,
            'player_effect_candidate': player_effect if type(player_effect) is bool else None,
            'enemy_effect_candidate': enemy_effect if type(enemy_effect) is bool else None,
            'display_param_candidate': field(info_sub, '_displayParam').get('value'),
            'open_candidate': True,
            'side_scope_candidate': (
                'world' if flags == (True, False, False) else
                'player' if flags == (False, True, False) else
                'enemy' if flags == (False, False, True) else None),
            'duration_semantics': None,
            'visibility': 'unverified',
            'state_authority': False,
        }
    effect_items = []
    effect_items_complete = not result['truncated']
    for node in nodes.values():
        if node.get('type') != 'PKB.Battle.UserInterface.BattleInfomationItem':
            continue
        if node.get('unavailable'):
            effect_items_complete = False
            break
        effect_data = nodes.get(ref(node, '<EffectData>k__BackingField'), {})
        if effect_data.get('unavailable'):
            effect_items_complete = False
            break
        effect_items.append({
            'object': node['object'],
            'title': label(field(node, '_titleText').get('reference')) or None,
            'turn_text': label(field(node, '_turnText').get('reference')) or None,
            'index_candidate': field(node, '<Index>k__BackingField').get('value'),
            'param_candidate': field(node, '<Param>k__BackingField').get('value'),
            'effect_md_id_candidate': field(effect_data, 'MdId').get('value'),
            'life_span_turn_candidate': field(effect_data, 'LifeSpanTurn').get('value'),
            'elapsed_turn_candidate': field(effect_data, 'ElapsedTurn').get('value'),
            'step_or_count_candidate': field(effect_data, 'StepOrCount').get('value'),
            'pokemon_object': ref(node, '_pokemonData'),
            'ownership_basis': 'untrusted_battle_information_item_pokemondata',
            'duration_semantics': None,
            'state_authority': False,
        })
    if effect_items_complete and effect_items:
        result['battle_info_effect_item_candidates'] = effect_items
    for row in result['moves'] + result['targets']:
        button = nodes.get(row['object'], {})
        processor = nodes.get(ref(button, '<Select>k__BackingField'), {})
        flag = field(processor, '_isInteractable').get('value')
        owner_matches = ref(processor, '_button') == row['object']
        row['interactable_candidate'] = flag if type(flag) is bool and owner_matches and not processor.get('unavailable') else None
        # Interactable is an input-widget flag, not yet a complete legality mask.
        row['enabled'] = None
    for row in result['popups']:
        item = nodes.get(row['object'], {})
        controller = nodes.get(ref(item, '_controller'), {})
        playing = field(controller, '<IsPlayAnimation>k__BackingField').get('value')
        row['animation_playing_candidate'] = playing if type(playing) is bool and not controller.get('unavailable') else None
        row['animation_state_encoding'] = deepcopy(field(controller, '_currentState')) or None
        row['activation'] = None
    result['legality_snapshot'] = legality_snapshot(result)
    return result


def world_graph_observations(graph):
    """Extract native world/side/team evidence. Does not apply tracker state."""
    if graph.get('capturePolicy') != 'focused_world_native_v1':
        raise ValueError('Unexpected world capture policy')
    if not isinstance(graph.get('nodes'), list) or len(graph['nodes']) > 384 or type(graph.get('truncated')) is not bool:
        raise ValueError('Invalid world graph bounds')
    nodes = {n['object']: n for n in graph.get('nodes', [])}
    if len(nodes) != len(graph['nodes']):
        raise ValueError('Duplicate world graph identity')

    def field(node, name):
        matches = [v for k, v in node.get('fields', {}).items() if k.rsplit('.', 1)[-1] == name]
        return matches[0] if len(matches) == 1 else {}

    def ref(node, name):
        value = field(node, name).get('reference') or {}
        return value.get('object') if not value.get('unavailable') else None

    def list_members(node, name):
        collection = nodes.get(ref(node, name), {})
        size = field(collection, '_size').get('value')
        array = nodes.get(ref(collection, '_items'), {})
        elements = array.get('elements', [])
        if type(size) is not int or not 0 <= size <= 256 or len(elements) < size:
            return []
        return [(entry or {}).get('object') for entry in elements[:size]]

    def member_entries(node, name):
        array = nodes.get(ref(node, name), {})
        if array.get('unavailable'):
            return []
        return [entry or {} for entry in array.get('elements', [])]

    def members(node, name):
        return [entry.get('object') for entry in member_entries(node, name)]

    def collection_members(node, name):
        values = list_members(node, name)
        return values if values else members(node, name)

    def effect_rows(management_object):
        management = nodes.get(management_object, {}) if management_object else {}
        rows = []
        for item_object in collection_members(management, 'EffectList'):
            if not item_object:
                continue
            node = nodes.get(item_object, {})
            if (
                node.get('type') != '.EffectData'
                or node.get('unavailable')
                or node.get('opaque') is True
            ):
                continue
            source_ref = field(node, 'SourcePokemonData').get('reference') or {}
            source_object = (
                source_ref.get('object') if not source_ref.get('unavailable') else None
            )
            source = nodes.get(source_object, {}) if source_object else {}
            source_withheld = (
                source_ref.get('withheld') == 'not_proven_player_owned'
                or source_ref.get('opaque') is True
                or source.get('withheld') == 'not_proven_player_owned'
                or source.get('opaque') is True
            )
            rows.append({
                'object': item_object,
                'effect_md_id_candidate': field(node, 'MdId').get('value'),
                'ex_kind_id_candidate': field(node, 'ExKindID').get('value'),
                'life_span_turn_candidate': field(node, 'LifeSpanTurn').get('value'),
                'elapsed_turn_candidate': field(node, 'ElapsedTurn').get('value'),
                'step_or_count_candidate': field(node, 'StepOrCount').get('value'),
                'source_pokemon_object': source_object,
                'source_pokemon_expanded': (
                    bool(source_object)
                    and source_object in nodes
                    and not source_withheld
                    and not source.get('unavailable')
                ),
                'remaining_turns_candidate': remaining_turns_candidate(
                    field(node, 'LifeSpanTurn').get('value'),
                    field(node, 'ElapsedTurn').get('value'),
                ),
                'duration_semantics': None,
                'state_authority': False,
            })
        return rows

    def typed_value(node, name, expected):
        value = field(node, name).get('value')
        return value if type(value) is expected else None

    def pokemon_row(entry):
        if not isinstance(entry, dict):
            entry = {'object': entry} if entry else {}
        item_object = entry.get('object')
        node = nodes.get(item_object, {}) if item_object else {}
        withheld = (
            entry.get('withheld') == 'not_proven_player_owned'
            or entry.get('opaque') is True
            or node.get('withheld') == 'not_proven_player_owned'
            or node.get('opaque') is True
        )
        missing = bool(item_object) and item_object not in nodes
        if not item_object:
            return {'object': None, 'expanded': False, 'withheld': None}
        expanded = not withheld and not missing and not node.get('unavailable')
        if not expanded:
            return {
                'object': item_object,
                'expanded': False,
                'withheld': (
                    entry.get('withheld')
                    or node.get('withheld')
                    or 'not_proven_player_owned'
                ),
            }
        return {
            'object': item_object,
            'expanded': True,
            'withheld': None,
            'group_index_candidate': field(node, '<GroupIndex>k__BackingField').get('value'),
            'substitute_candidate': field(node, '<IsSubstitute>k__BackingField').get('value'),
            'enter_field_candidate': field(node, 'IsEnterField').get('value'),
            'ability_md_id_candidate': typed_value(node, '<AbilityMdId>k__BackingField', int),
            'last_ability_md_id_candidate': typed_value(
                node, '<LastAbilityMdId>k__BackingField', int),
            'item_md_id_candidate': typed_value(node, '<ItemMdId>k__BackingField', int),
            'mega_mode': typed_value(node, '<IsMegaMode>k__BackingField', bool),
            'fainting': typed_value(node, '<IsFainting>k__BackingField', bool),
            'volatile_effects': effect_rows(
                ref(node, '<VolatileEffectManagement>k__BackingField')),
            'pokemon_field_effects': effect_rows(
                ref(node, '<FieldEffectManagement>k__BackingField')),
        }

    def position_row(position_object, *, local_objects, local_by_object):
        node = nodes.get(position_object, {}) if position_object else {}
        posinf = field(node, '<PosInf>k__BackingField')
        posinf_hex = None
        if isinstance(posinf.get('prefixHex'), str) and posinf.get('prefixHex'):
            posinf_hex = posinf.get('prefixHex')[:8]
        elif isinstance(posinf.get('value'), str) and posinf.get('value'):
            posinf_hex = posinf.get('value')[:8]
        registered_ref = field(node, '<RegistedPokemon>k__BackingField').get('reference') or {}
        last_ref = field(node, '<LastRegistedPokemon>k__BackingField').get('reference') or {}
        registered_object = (
            registered_ref.get('object') if not registered_ref.get('unavailable') else None
        )
        last_registered_object = (
            last_ref.get('object') if not last_ref.get('unavailable') else None
        )
        registered_node = nodes.get(registered_object, {}) if registered_object else {}
        withheld = (
            registered_ref.get('withheld') == 'not_proven_player_owned'
            or registered_ref.get('opaque') is True
            or registered_node.get('withheld') == 'not_proven_player_owned'
            or registered_node.get('opaque') is True
        )
        local = registered_object in local_objects if registered_object else False
        last_local = last_registered_object in local_objects if last_registered_object else False
        pos_type = node.get('type')
        is_position = pos_type is None or str(pos_type).endswith('PositionData')
        if not position_object:
            validation = 'unavailable'
        elif node.get('unavailable') or not is_position:
            validation = 'unavailable' if node.get('unavailable') else 'empty'
        elif not registered_object:
            validation = 'empty'
        elif withheld and not local:
            validation = 'withheld'
            registered_object = None
        elif withheld:
            validation = 'unavailable'
        elif local_by_object.get(registered_object, {}).get('fainting') is True:
            validation = 'fainting'
        elif local:
            validation = 'current'
        else:
            validation = 'unavailable'
        return {
            'position_object': position_object,
            'registered_pokemon_object': registered_object if validation in ('current', 'fainting') else None,
            'last_registered_pokemon_object': last_registered_object if last_local else None,
            'posinf_prefix_hex': posinf_hex,
            'validation': validation,
            'state_authority': False,
        }

    users = [n for n in nodes.values()
             if n.get('type') == 'PKB.Battle.BattleUserData' and not n.get('unavailable')]
    user = users[0] if len(users) == 1 else {}
    world = nodes.get(ref(user, '<World>k__BackingField'), {}) if user else {}
    if world.get('type') != '.WorldData' or world.get('unavailable'):
        world = next((n for n in nodes.values()
                      if n.get('type') == '.WorldData' and not n.get('unavailable')), {})
    partial = bool(graph.get('partial') or (world and not user))
    teams = []
    for team_object in collection_members(user, '_listTeamData'):
        team = nodes.get(team_object, {})
        if team.get('type') != '.TeamData' or team.get('unavailable'):
            continue
        local = field(team, '<IsLocalPlayer>k__BackingField').get('value')
        poke = [pokemon_row(item) for item in member_entries(team, '_arrayPoke')]
        entry = [pokemon_row(item) for item in member_entries(team, '_arrayEntryPoke')]
        teams.append({
            'object': team_object,
            'team_index_candidate': field(team, '<TeamIndex>k__BackingField').get('value'),
            'local_player_candidate': local if type(local) is bool else None,
            'pokemon': poke,
            'entry_pokemon': entry,
            'ownership_basis': (
                'teamdata_is_local_player' if local is True else
                'opponent_team_opaque' if local is False else
                'local_player_flag_unavailable'
            ),
            'state_authority': False,
        })
    local_objects = set()
    local_by_object = {}
    for team in teams:
        if team.get('local_player_candidate') is not True:
            continue
        for row in team.get('pokemon') or []:
            obj = row.get('object')
            if obj and row.get('expanded'):
                local_objects.add(obj)
                local_by_object[obj] = row
    sides = []
    if not partial:
        for side_object in members(world, '_arraySide') or collection_members(world, '_arraySide'):
            side = nodes.get(side_object, {})
            if side.get('type') != '.SideData' or side.get('unavailable'):
                continue
            position_objects = members(side, '_arrayPosition')
            positions = [
                {'array_index': index, **position_row(
                    position_object,
                    local_objects=local_objects,
                    local_by_object=local_by_object,
                )}
                for index, position_object in enumerate(position_objects)
            ]
            sides.append({
                'object': side_object,
                'side_index_candidate': field(side, '<SideIndex>k__BackingField').get('value'),
                'effects': effect_rows(ref(side, '<FieldEffectManagement>k__BackingField')),
                'position_objects': position_objects,
                'positions': positions,
                'state_authority': False,
            })
    root = graph.get('root') if isinstance(graph.get('root'), dict) else {}
    root_object = root.get('object')
    if not isinstance(root_object, str) or not re.fullmatch(r'0x[0-9a-f]+', root_object):
        root_object = None
    return {
        'schema_version': 1,
        'capture_policy': 'focused_world_native_v1',
        'snapshot_root': root_object,
        'truncated': bool(graph.get('truncated')),
        'local_player_team_index_candidate': field(user, '<LocalPlayerTeamIndex>k__BackingField').get('value'),
        # Raw enum values only. Singles/doubles meanings require paired live
        # captures before they can select a helper format.
        'battle_type_code_candidate': field(user, '<BattleType>k__BackingField').get('value'),
        'user_battle_rule_code_candidate': field(user, '<BattleRule>k__BackingField').get('value'),
        'world_battle_rule_code_candidate': field(world, '<BattleRule>k__BackingField').get('value'),
        'replay_mode_candidate': field(user, 'IsReplayMode').get('value'),
        'spectators_mode_candidate': field(user, '<IsSpectatorsMode>k__BackingField').get('value'),
        'game_elapsed_turns_candidate': field(world, '<GameElapsedTurns>k__BackingField').get('value'),
        'weather_id_candidate': field(world, '<CurrentWeatherId>k__BackingField').get('value'),
        'weather_lifespan_turn_candidate': field(world, '<CurrentWeatherIifeSpanTurn>k__BackingField').get('value'),
        'weather_elapsed_turn_candidate': field(world, '<CurrentWeatherElapsedTurn>k__BackingField').get('value'),
        'weather_remaining_turns_candidate': remaining_turns_candidate(
            field(world, '<CurrentWeatherIifeSpanTurn>k__BackingField').get('value'),
            field(world, '<CurrentWeatherElapsedTurn>k__BackingField').get('value'),
        ),
        'world_effects': effect_rows(ref(world, '<FieldEffectManagement>k__BackingField')),
        'sides': sides,
        'teams': teams,
        'partial': partial,
        'duration_semantics': None,
        'state_authority': False,
    }


def is_observation_payload(payload) -> bool:
    return isinstance(payload, dict) and payload.get('payload_form') == 'observation'


def ui_graph_observation(payload):
    """Accept a raw UI graph or a compact observation payload."""

    if is_observation_payload(payload):
        return payload
    return graph_observations(payload)


def world_graph_observation(payload):
    """Accept a raw world graph or a compact observation payload."""

    if is_observation_payload(payload):
        return payload
    return world_graph_observations(payload)


def compact_journal_payload(kind: str, payload):
    """Replace 1 Hz forensic dumps with the observation the pipeline already uses.

    Unknown native IDs stay in the observation. Raw node tables are kept only when
    the journal is not compacted (screenshot forensics / --raw-journal).
    """

    if kind == 'ui_text_snapshot' and isinstance(payload, dict) and 'texts' in payload:
        texts = payload.get('texts')
        compact = {key: value for key, value in payload.items() if key != 'texts'}
        compact['texts_omitted'] = True
        compact['text_count'] = len(texts) if isinstance(texts, list) else 0
        return compact
    if kind == 'battle_ui_graph_candidate' and isinstance(payload, dict) and isinstance(
            payload.get('nodes'), list):
        try:
            observed = graph_observations(payload)
        except (ValueError, TypeError, KeyError):
            return payload
        observed['payload_form'] = 'observation'
        observed['capture_policy'] = 'focused_ui_native_v2'
        return observed
    if kind == 'battle_world_graph_candidate' and isinstance(payload, dict) and isinstance(
            payload.get('nodes'), list):
        try:
            observed = world_graph_observations(payload)
        except (ValueError, TypeError, KeyError):
            return payload
        observed['payload_form'] = 'observation'
        return observed
    if kind == 'battle_world_graph_partial' and isinstance(payload, dict) and isinstance(
            payload.get('nodes'), list):
        try:
            observed = world_graph_observations(payload)
        except (ValueError, TypeError, KeyError):
            return payload
        observed['payload_form'] = 'observation'
        observed['partial'] = True
        observed['sides'] = []
        observed['local_player_team_index_candidate'] = None
        return observed
    return payload


class DirectObservationAdapter:
    """A single journal clock, explicit TTLs and sticky transport failure."""
    def __init__(self):
        self.hud = HudEvidenceAdapter()
        self.info = self.ui = None
        self.info_time = self.ui_time = None
        self.world = self.world_time = None
        self.world_unavailable = None
        self.popups = self.popup_time = None
        self.ui_root = None
        self.scene_generation = 0
        self.stop_requested = False
        self.ended = False

    def consume(self, event):
        terminal_kinds = {'detached', 'finished'}
        stop_kinds = {'operator_stop', 'interrupted'}
        if self.ended:
            # Permit the recorder's ordered shutdown tail (for example operator
            # stop -> expected detach -> finished), but never accept fresh state
            # in the same journal after a terminal boundary.
            self.hud.consume(event)
            kind = event.get('kind')
            bad_terminal = ((kind == 'detached' and
                             event.get('payload', {}).get('expected') is not True) or
                            (kind == 'finished' and
                             event.get('payload', {}).get('failed') is True))
            if kind not in terminal_kinds or bad_terminal:
                self.hud.failed = True
                self.hud.reason = 'journal_integrity_failure'
            self.hud.rows, self.hud.snapshot_time = [], None
            self.info = self.ui = self.info_time = self.ui_time = None
            self.world = self.world_time = None
            self.world_unavailable = None
            self.popups = self.popup_time = None
            self.ui_root = None
            return
        if self.stop_requested:
            # Poll timers can already have queued bounded samples when the host
            # requests a stop. Sequence them, but keep the state barrier closed
            # while the agent drains toward detach/finish.
            self.hud.consume(event)
            kind = event.get('kind')
            bad_terminal = ((kind == 'detached' and
                             event.get('payload', {}).get('expected') is not True) or
                            (kind == 'finished' and
                             event.get('payload', {}).get('failed') is True))
            if bad_terminal:
                self.hud.failed = True
                self.hud.reason = 'journal_integrity_failure'
            if kind in terminal_kinds:
                self.ended = True
            self.hud.rows, self.hud.snapshot_time = [], None
            self.info = self.ui = self.info_time = self.ui_time = None
            self.world = self.world_time = None
            self.world_unavailable = None
            self.popups = self.popup_time = None
            self.ui_root = None
            return
        self.hud.consume(event)
        kind, now = event['kind'], event['host_monotonic_ns']
        if ((kind == 'finished' and event.get('payload', {}).get('failed')) or
                (kind == 'detached' and event.get('payload', {}).get('expected') is not True)):
            self.hud.failed = True
            self.hud.rows = []
            self.hud.reason = 'journal_integrity_failure'
        if kind in stop_kinds:
            self.stop_requested = True
        if kind in terminal_kinds:
            self.ended = True
        if kind == 'battle_world_graph_unavailable':
            self.world = self.world_time = None
            payload = event.get('payload') if isinstance(event.get('payload'), dict) else event
            reason = migrate_legacy_reason(payload) if isinstance(payload, dict) else None
            if not isinstance(reason, str) or not reason:
                reason = payload.get('reason') if isinstance(payload, dict) else None
            self.world_unavailable = {
                'reason': reason if isinstance(reason, str) and reason else 'unavailable',
                'sequence': event.get('sequence'),
                'sticky': sticky_world_unavailable(reason if isinstance(reason, str) else None),
            }
            if isinstance(payload, dict):
                for key in (
                    'instanceCount', 'filteredInstanceCount', 'worldInstanceCount',
                    'liveWorldInstanceCount', 'sceneInstanceCount', 'acquisitionLatencyMs',
                    'ownedAvailable', 'sceneAvailable', 'state', 'source',
                ):
                    if key in payload:
                        self.world_unavailable[key] = payload[key]
        if kind == 'battle_world_graph_root_invalidated':
            self.world = self.world_time = None
            payload = event.get('payload') if isinstance(event.get('payload'), dict) else event
            reason = payload.get('reason') if isinstance(payload, dict) else None
            self.world_unavailable = {
                'reason': reason if isinstance(reason, str) and reason else 'owned_pointer_moved',
                'sequence': event.get('sequence'),
                'sticky': False,
            }
        if self.hud.failed or kind in terminal_kinds or kind in stop_kinds:
            self.info = self.ui = self.info_time = self.ui_time = None
            self.world = self.world_time = None
            if kind in terminal_kinds or kind in stop_kinds:
                self.world_unavailable = None
            self.popups = self.popup_time = None
            self.ui_root = None
            return
        if kind == 'popup_unavailable':
            self.popups = self.popup_time = None
        if kind == 'popup_snapshot_candidate':
            self.popups = self.popup_time = None
            try:
                payload = event['payload']
                items = payload['items']
                if not isinstance(items, list) or not 1 <= len(items) <= 4:
                    raise ValueError('Invalid popup count')
                seen = set()
                for item in items:
                    identity = item['object']
                    if identity in seen or not re.fullmatch(r'0x[0-9a-f]+', identity):
                        raise ValueError('Invalid popup identity')
                    seen.add(identity)
                    time = item['animationTime']
                    if type(item['animationPlaying']) is not bool or type(time) not in (int, float) or not math.isfinite(time) or time < 0:
                        raise ValueError('Invalid popup timing')
                    state = item.get('animationState')
                    if state is not None and (type(state) is not int or not -128 <= state <= 128):
                        raise ValueError('Invalid popup animation state')
                    if item.get('side') is not None or item.get('activationVerified') is not False:
                        raise ValueError('Unvalidated popup authority')
                    icon = item.get('pokemonIconCandidate')
                    if icon is not None and normalize_pokemon_icon_candidate(icon) is None:
                        raise ValueError('Invalid popup PokemonIcon candidate')
                    raw_icon = item.get('pokemonIconRawCandidate')
                    if (raw_icon is not None and
                            normalize_pokemon_icon_raw_candidate(raw_icon) is None):
                        raise ValueError('Invalid raw popup PokemonIcon candidate')
                self.popups, self.popup_time = deepcopy(items), now
            except (ValueError, TypeError, KeyError, AttributeError):
                pass
        if kind == 'battle_info_unavailable':
            self.info = self.info_time = None
        if kind == 'battle_ui_graph_unavailable':
            self.ui = self.ui_time = None
        if kind == 'battle_info_candidate':
            try:
                self.info = normalize_battle_info_panels(event['payload'])
                self.info_time = now
            except (ValueError, TypeError, KeyError, AttributeError):
                self.info = self.info_time = None
        if kind == 'battle_ui_graph_candidate':
            try:
                value = ui_graph_observation(event['payload'])
                root = value.get('snapshot_root')
                if root is not None and self.ui_root is not None and root != self.ui_root:
                    self.scene_generation += 1
                    self.info = self.info_time = self.popups = self.popup_time = None
                    self.world = self.world_time = None
                    self.world_unavailable = None
                    self.hud.rows, self.hud.snapshot_time = [], None
                    self.hud.reason = 'scene_transition'
                if root is not None:
                    self.ui_root = root
                self.ui = value
                self.ui_time = now
            except (ValueError, TypeError, KeyError, AttributeError):
                self.ui = self.ui_time = None
        if kind == 'battle_world_graph_candidate':
            try:
                self.world = world_graph_observation(event['payload'])
                self.world_time = now
                self.world_unavailable = None
            except (ValueError, TypeError, KeyError, AttributeError):
                self.world = self.world_time = None
        if kind == 'battle_world_graph_partial':
            try:
                payload = event['payload']
                if isinstance(payload, dict):
                    payload = dict(payload)
                    payload['partial'] = True
                self.world = world_graph_observation(payload)
                self.world['partial'] = True
                self.world['sides'] = []
                self.world['local_player_team_index_candidate'] = None
                self.world_time = now
                self.world_unavailable = None
            except (ValueError, TypeError, KeyError, AttributeError):
                self.world = self.world_time = None

    def snapshot(self, now):
        def fresh(value, timestamp, ttl):
            return deepcopy(value) if timestamp is not None and 0 <= now-timestamp <= ttl else None
        ui = fresh(self.ui, self.ui_time, 2_500_000_000)
        world = fresh(self.world, self.world_time, 2_500_000_000)
        if ui is not None and world is not None:
            ui['native_world_candidate'] = world
            ui['native_world_source_time_ns'] = self.world_time
            turns = world.get('game_elapsed_turns_candidate')
            if type(turns) is int:
                ui['game_elapsed_turns_candidate'] = turns
            ui['legality_snapshot'] = legality_snapshot(ui)
        return {'hud': self.hud.snapshot(now),
                'info': fresh(self.info, self.info_time, 1_500_000_000),
                'ui': ui,
                'world': world,
                'popup_lifecycle': fresh(self.popups, self.popup_time, 1_500_000_000),
                'source_times_ns': {'ui': self.ui_time, 'info': self.info_time,
                                    'world': self.world_time,
                                    'popup_lifecycle': self.popup_time,
                                    'hud': self.hud.snapshot_time},
                'scene_generation': self.scene_generation,
                'world_unavailable': deepcopy(self.world_unavailable),
                'integrity_failed': self.hud.failed, 'state_authority': False,
                'command_ready': None, 'blocking_gaps': [
                    'visibility', 'stable_roster_and_slot_identity', 'legal_actions',
                    'complete_ordered_events', 'input_acknowledgement']}
