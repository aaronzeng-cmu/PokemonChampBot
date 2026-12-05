"""Exercise the slot-aware actor against requests from the pinned Showdown engine."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from scripts.selfplay_native_teacher import _index, settings  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.native_slot_policy import EMPTY, NativeSlotPolicy, SlotObservation  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import seed_runtime  # noqa: E402


BRIDGE = ROOT/'scripts/selfplay_native_slot_reference.js'


def _cases(path, corpus):
    plan = archive.strict_json(path)
    ix, teams = plan['rows'], plan['teams']
    denied_families, denied_teams = reserved()
    require(not denied_families.intersection(teams['families'].values()) and not denied_teams.intersection(teams['ids']),
            'Reference slot test crossed the reservation')
    rows = [row for s in sorted(ix) for row in ix[s][:8]]
    # Side mirrors share physical teams and a seed. Once per physical fixture is enough.
    rows = [row for row in rows if row['learner_side'] == 0]
    return [{'format_id': REGULATION.doubles_format, 'information_mode': mode, 'seed': row['seed'],
             'teams': [[corpus.runtime_team(teams['ids'][index])[i] for i in order]
                       for index, order in zip(row['teams'], row['permutations'], strict=True)]}
            for row in rows for mode in ('cts', 'ots')]


def _probe(pk, channel, packet, obs_layout, model, counts):
    channel.feed_many(packet['lines'])
    request = packet['request']
    if request is not None:
        channel.feed('|request|'+json.dumps(request, separators=(',', ':')))
    if not packet['commands'] or packet['held']:
        return
    require(channel.needs_action and not channel.error and not channel.unknown_names, 'Pinned player request could not be read')
    obs = channel.obs
    mask = channel.mask
    view = channel.view
    features = obs_layout.encode(obs, view)
    active = features[obs_layout.width:obs_layout.width+2].astype(int).tolist()
    owners = {slot: row for slot, row, hp in packet['ownActive'] if hp > 0}
    require(all(active[slot] == row for slot, row in owners.items()), 'Pinned request moved a live Pokémon to a different slot')
    counts['empty_or_fainted_own_slots'] += sum(slot not in owners for slot in range(2))
    indexed = {_index(text, view, pk): text for text in packet['commands']}
    require(len(indexed) == len(packet['commands']), 'Pinned command indices collided')
    common = np.zeros_like(mask)
    known = list(indexed)
    common[known] = mask[known]
    require(common.any(), 'Pinned and native request have disjoint legal choices')
    counts['additional_reference_choices'] += len(known)-int(common.sum())
    counts['additional_channel_choices'] += int(mask.sum())-int(common.sum())
    counts['legal_mask_intersection'] += int(common.sum())
    with torch.no_grad():
        logp, value = model(torch.as_tensor(features[None, :]), torch.as_tensor(common[None, :]))
    chosen = int(logp.argmax(dim=1)[0])
    require(common[chosen] and torch.allclose(logp.exp().sum(), torch.tensor(1.)) and bool(torch.isfinite(value).all()),
            'Structured policy emitted an invalid distribution')
    translated = channel.choice(chosen)
    require(translated == indexed[chosen], 'Pinned Showdown command failed to round-trip')
    counts[packet['phase']] += 1
    counts['native_planned_choices'] += 1
    counts['reference_played_choice_supported'] += int(_index(packet['selected'], view, pk) in np.flatnonzero(common))
    counts['mega_menus'] += any(' mega' in text for text in indexed.values())
    counts['ally_target_menus'] += any(' -1' in text or ' -2' in text for text in indexed.values())


def run(out, screen_plan):
    started = time.perf_counter()
    pk = load_pikapro()
    from pikapro.rl import ChannelSession, VecEnv, action_table

    _, _, corpora, work, _ = settings()
    build = archive.manifest(archive.checked(work['build']))
    cases = _cases(screen_plan, corpora['train'])
    out = fresh_output(out)
    out.mkdir(parents=True)
    seed_runtime(2026112805)
    recorded = subprocess.run(['node', str(BRIDGE), str(build['engine_root'])], input=json.dumps(cases),
                              capture_output=True, text=True, encoding='utf-8', timeout=120)
    require(recorded.returncode == 0, 'Pinned Showdown fixture failed: '+recorded.stderr[-2000:])
    traces = json.loads(recorded.stdout)
    first = VecEnv(FORMAT, n=1, teams=tuple(traces[0]['ownTeams']), threads=1, masks='joint', opponent='external')
    obs_layout = SlotObservation.from_columns(first.observation['columns'])
    del first
    model = NativeSlotPolicy(obs_layout, action_table(FORMAT), pk.ActionSpace(FORMAT).slot_size).eval()
    counts = Counter()
    modes = Counter()
    for trace in traces:
        channels = [ChannelSession(REGULATION.doubles_format, masks='joint', username=f'p{i+1}', team=team)
                    for i, team in enumerate(trace['ownTeams'])]
        for boundary in trace['boundaries']:
            counts['corrections'] += not boundary['accepted']
            for channel, packet in zip(channels, boundary['packets'], strict=True):
                _probe(pk, channel, packet, obs_layout, model, counts)
        require(trace['boundaries'][-1]['rewards'] in ([1, -1], [-1, 1], [0, 0]), 'Pinned reference reward invalid')
        modes[trace['mode']] += 1
    require(counts['preview'] == 2*len(traces) and counts['move'] > 0 and counts['replacement'] > 0
            and counts['empty_or_fainted_own_slots'] > 0 and counts['mega_menus'] > 0,
            'Pinned reference fixtures lack a required request type')
    path = out/'report.json'
    write_json(path, {'spent_plan': binding(screen_plan), 'cases': len(cases), 'sheets': modes, 'counts': counts,
                      'reference_build': work['build'], 'bridge': binding(BRIDGE), 'source': file_hash(Path(__file__)),
                      'policy_source': binding(ROOT/'src/doubles/selfplay/native_slot_policy.py'),
                      'final_family_games': 0, 'wall_seconds': time.perf_counter()-started})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spent-plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out, args.spent_plan), flush=True)
