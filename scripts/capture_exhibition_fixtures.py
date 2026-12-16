"""Capture deterministic player-channel fixtures from the local exhibition service."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.exhibition.service import ExhibitionConfig, ExhibitionService


FIXTURES = ROOT / 'tests/exhibition_ui/fixtures'
PIVOTS = {'uturn', 'partingshot', 'flipturn', 'voltswitch'}


def leads_for(name, team):
    mons = team['mons']
    if name == 'commander':
        return [m['roster_id'] for species in ('dondozo', 'tatsugiri') for m in mons
                if m['species_id'].startswith(species) and
                (species == 'dondozo' or m['ability_id'] == 'commander')]
    if name == 'ots_mega':
        return [m['roster_id'] for m in mons if m['mega']][:1]
    if name == 'pivot':
        return [m['roster_id'] for m in mons if PIVOTS.intersection(m['move_ids'])][:1]
    return []


def choose(rng, name, ui, leads):
    if ui['phase'] == 'preview':
        return {'order': rng.choice([order for order in ui['preview_orders']
                                     if order[:len(leads)] == leads])}
    pairs = ui['legal_pairs']
    if name in ('ots_mega', 'pivot'):
        preferred = [{a['code'] for a in slot if (
            a.get('mechanic', '').startswith('mega') if name == 'ots_mega'
            else a.get('move_id') in PIVOTS)} for slot in ui['slots']]
        choices = [k for k, (a, b) in enumerate(pairs) if a in preferred[0] or b in preferred[1]]
        if choices:
            return {'command_index': rng.choice(choices)}
    return {'command_index': rng.randrange(len(pairs))}


def capture(service, teams, name, seed):
    rng = random.Random(seed)
    if name in ('ots_mega', 'pivot', 'commander'):
        count = 2 if name == 'commander' else 1
        team = next(t for t in teams if len(leads_for(name, t)) == count)
    else:
        team = rng.choice(teams)
    opponent = rng.choice([t for t in teams if t != team])
    created = service.create_battle(
        human_team_id=team['team_id'], bot_team_id=opponent['team_id'],
        sheet_mode='cts' if name == 'cts' else 'ots', is_test=True,
        seed=[rng.randrange(65536) for _ in range(4)], bot_policy_seed=seed)
    state = created['battle']
    session = (state['battle_id'], created['player_token'])
    steps = []
    offset = 0
    while True:
        # Preserve service log pages and request DTOs. Drop per-run identity and timing.
        step = {k: v for k, v in state.items() if k not in {
            'battle_id', 'created_at', 'last_activity_at', 'last_bot_ms'}}
        step['public_log'] = [line for line in state['public_log'] if not line.startswith('|t:|')]
        step['log_offset'] = offset
        offset += len(step['public_log'])
        step['log_total'] = offset
        steps.append(step)
        if state['status'] != 'active':
            return steps
        since = state['log_total']
        if len(steps) > 80:
            state = service.forfeit_battle(*session, log_since=since)
        else:
            action = choose(rng, name, state['ui'], leads_for(name, team))
            state = service.submit_action(*session, decision_id=state['ui']['decision_id'],
                                          log_since=since, **action)


def contains_scenario(name, steps):
    lines = [line for step in steps for line in step['public_log']]
    if name == 'pivot':
        return any(s['phase'] == 'pivot' for s in steps)
    if name == 'ots_mega':
        return any(line.startswith('|-mega|p1') for line in lines)
    if name == 'commander':
        return any(line.startswith('|-activate|p1') and 'Commander' in line for line in lines)
    if name == 'double_ko':
        slots = set()
        for line in lines:
            if line.startswith('|turn|'):
                slots.clear()
            match = re.match(r'^\|faint\|(p[12])([ab]):', line)
            if match:
                side, slot = match.groups()
                slots.add((side, slot))
                if (side, 'a') in slots and (side, 'b') in slots:
                    return True
        return False
    return True


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as work:
        service = ExhibitionService(ExhibitionConfig(db_path=Path(work) / 'fixture.sqlite',
                                    device='cpu', torch_threads=1, allow_test_controls=True))
        try:
            dex = json.loads(service.dex.responses['en'][0])
            teams = service.public_config()['pool_teams']
            for name, first_seed in [('ots_mega', 101), ('commander', 201), ('pivot', 301),
                                     ('cts', 401), ('double_ko', 501)]:
                for seed in range(first_seed, first_seed + 200):
                    steps = capture(service, teams, name, seed)
                    if contains_scenario(name, steps):
                        data = json.dumps({'dex': dex, 'steps': steps}, ensure_ascii=False,
                                          sort_keys=True, separators=(',', ':')).encode() + b'\n'
                        if len(data) >= 1_000_000:
                            continue
                        (FIXTURES / f'{name}.json').write_bytes(data)
                        print(f'{name}: seed {seed}, {len(steps)} steps, {len(data)} bytes', flush=True)
                        break
                else:
                    if name != 'double_ko':
                        raise RuntimeError(f'No qualifying game for {name}')
                    print('double_ko: no qualifying game in 200 seeds')
        finally:
            service.close()
            # Release cyclic sqlite connection objects before Windows unlinks the temp DB.
            gc.collect()


if __name__ == '__main__':
    main()
