"""Score the published preview lead head on held-out public Arena replays."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


PAIRS = tuple(combinations(range(6), 2))
SIDES = ('p1', 'p2')
ILLUSION_PREVIEW = frozenset(('zorua', 'zoroark'))
DESIGN = {'split_salt': 'arena-preview-v1', 'max_test_games_per_bot_pair': 48,
          'frequency_prior_opportunities': 30, 'bootstrap_draws': 4000, 'bootstrap_seed': 2026112804,
          'max_wall_seconds': 1200, 'min_test_games': 128, 'min_test_families': 4}


def _id(name):
    return re.sub('[^a-z0-9]+', '', name.casefold())


def _family(bot):
    author = (bot.get('author') or '').casefold().strip()
    if author:
        return 'author:' + author
    name = bot['name'].casefold()
    version = (bot.get('version') or '').casefold()
    if version and name.endswith(version):
        name = name[:-len(version)].rstrip(' -_.')
    return 'name:' + _id(name)


def _family_order(name):
    return hashlib.sha256((DESIGN['split_salt']+'\0'+name).encode()).hexdigest()


@dataclass(frozen=True)
class Battle:
    number: int
    families: tuple[str, str]
    rosters: tuple[tuple[str, ...], tuple[str, ...]]
    leads: tuple[int, int]

    @property
    def roster_groups(self):
        return tuple(tuple(sorted(roster)) for roster in self.rosters)


def _public_preview(log, species):
    rosters, opening = {s: [] for s in SIDES}, {s: {} for s in SIDES}
    started = False
    first_turn = False
    for line in log.splitlines():
        if line == '|start':
            started = True
        elif line == '|turn|1':
            first_turn = started
            break
        elif not started and line.startswith('|poke|'):
            _, _, side, details, *_ = line.split('|')
            if side in rosters:
                key = _id(details.split(',', 1)[0])
                rosters[side].append(species.get(key, key))
        elif started and line.startswith('|switch|'):
            _, _, ident, details, *_ = line.split('|')
            side, slot = ident[:2], ident[2:3]
            if side in opening and slot in ('a', 'b'):
                key = _id(details.split(',', 1)[0])
                opening[side].setdefault(slot, species.get(key, key))
    if not first_turn or any(len(rosters[s]) != 6 or len(set(rosters[s])) != 6 for s in SIDES):
        return None, 'missing_or_nonunique_preview'
    if any(ILLUSION_PREVIEW.intersection(rosters[s]) for s in SIDES):
        return None, 'possible_disguised_lead'
    if any(set(opening[s]) != {'a', 'b'} or not set(opening[s].values()) <= set(rosters[s])
           or len(set(opening[s].values())) != 2 for s in SIDES):
        return None, 'unidentified_leads'
    orders = tuple(tuple(rosters[s]) for s in SIDES)
    labels = tuple(PAIRS.index(tuple(sorted(rosters[s].index(p) for p in opening[s].values()))) for s in SIDES)
    return (orders, labels), None


def _day(path, meta, bots, species, deadline):
    counters = Counter()
    records = []
    previous = meta['firstId']-1
    with gzip.open(path, mode='rt', encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            number = record['id']
            require(previous < number <= meta['lastId'] and time.perf_counter() < deadline,
                    'Arena archive order or evaluation budget changed')
            previous = number
            counters['archive_records'] += 1
            if not (record['format'] == record['ladder'] == REGULATION.doubles_format
                    and record['teams'] == 'own' and record['rated'] is True and record['origin'] == 'ladder'
                    and record['bestOf'] in (None, 1) and record['pairOf'] is None):
                continue
            counters['eligible_format'] += 1
            if record['endReason'] != 'normal':
                counters['technical_end'] += 1
                continue
            counters['normal_completion'] += 1
            if any(record[s]['bot']['id'] not in bots for s in SIDES):
                counters['unrecognized_bot'] += 1
                continue
            # Read only the spectator protocol as a source of battle features
            # and lead labels. The archive also contains private team payloads.
            preview, reason = _public_preview(record['log'], species)
            if preview is None:
                counters[reason] += 1
                continue
            rosters, leads = preview
            families = tuple(bots[record[s]['bot']['id']] for s in SIDES)
            records.append(Battle(number, families, rosters, leads))
    require(counters['archive_records'] == meta['battles'] and previous == meta['lastId'], 'Incomplete Arena day')
    counters['identified_both_leads'] = len(records)
    return records, counters


def _split(early, late):
    families = sorted({family for battle in late for family in battle.families}, key=_family_order)
    held = set(families[:(len(families)+1)//2])
    groups = defaultdict(list)
    for battle in late:
        if set(battle.families) <= held:
            groups[tuple(sorted(battle.families))].append(battle)
    test = []
    for group, battles in sorted(groups.items()):
        order = sorted(battles, key=lambda row: digest([DESIGN['split_salt'], group, row.number]))
        test.extend(order[:DESIGN['max_test_games_per_bot_pair']])
    test_rosters = {roster for battle in test for roster in battle.roster_groups}
    train_eligible = [b for b in early if not held.intersection(b.families)]
    train = [b for b in train_eligible if not test_rosters.intersection(b.roster_groups)]
    observed_families = {f for b in test for f in b.families}
    require(len(test) >= DESIGN['min_test_games'] and len(observed_families) >= DESIGN['min_test_families'] and train,
            'Insufficient independent Arena matchups')
    require(not held.intersection(f for b in train for f in b.families)
            and not test_rosters.intersection(roster for b in train for roster in b.roster_groups),
            'A bot family or public roster crossed the replay split')
    return train, test, {'held_families': sorted(held), 'test_bot_pairs': len(groups),
                         'test_eligible_games': sum(map(len, groups.values())),
                         'early_roster_overlap_excluded': len(train_eligible)-len(train),
                         'test_rosters': len(test_rosters)}


def _pair_counts(train):
    wins, opportunities = Counter(), Counter()
    for battle in train:
        for roster, lead in zip(battle.rosters, battle.leads, strict=True):
            pairs = [tuple(sorted((roster[a], roster[b]))) for a, b in PAIRS]
            opportunities.update(pairs)
            wins[pairs[lead]] += 1
    return wins, opportunities


def _predict(weights, test, train):
    vocab, state = weights['vocab'], weights['state_dict']
    flows = [(b, side) for b in test for side in (0, 1)]
    indices = [[vocab.get(name, 0) for name in b.rosters[s]] for b, s in flows]
    others = [[vocab.get(name, 0) for name in b.rosters[1-s]] for b, s in flows]
    with torch.inference_mode():
        our = F.embedding(torch.tensor(indices), state['species_embed.weight'])
        their = F.embedding(torch.tensor(others), state['species_embed.weight'])
        pair = torch.tensor(PAIRS)
        a, b = our[:, pair[:, 0]], our[:, pair[:, 1]]
        features = torch.cat((a+b, (a-b).abs(), our.mean(1)[:, None].expand_as(a), their.mean(1)[:, None].expand_as(a)), -1)
        hidden = F.relu(F.linear(features, state['lead_head.0.weight'], state['lead_head.0.bias']))
        model = F.linear(hidden, state['lead_head.2.weight'], state['lead_head.2.bias']).squeeze(-1).softmax(1).numpy()
    wins, chances = _pair_counts(train)
    opportunities = DESIGN['frequency_prior_opportunities']
    baseline = []
    for battle, side in flows:
        roster = battle.rosters[side]
        pairs = [tuple(sorted((roster[a], roster[b]))) for a, b in PAIRS]
        values = np.array([(wins[p]+opportunities/len(PAIRS))/(chances[p]+opportunities) for p in pairs])
        baseline.append(values/values.sum())
    return flows, model, np.stack(baseline), float(np.mean(np.asarray(indices) == 0)), float(np.mean(np.asarray(others) == 0))


def _scores(probabilities, labels):
    observed = probabilities[np.arange(len(labels)), labels]
    best = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = best == labels
    bins = np.minimum((10*confidence).astype(int), 9)
    calibration = 0.
    for i in set(bins.tolist()):
        mask = bins == i
        calibration += mask.mean()*abs(correct[mask].mean()-confidence[mask].mean())
    return {'nll': float(-np.log(observed).mean()), 'top1': float(correct.mean()),
            'top3': float((np.argsort(-probabilities, axis=1, kind='stable')[:, :3] == labels[:, None]).any(axis=1).mean()),
            'brier': float((np.square(probabilities).sum(axis=1)-2*observed+1).mean()), 'ece': float(calibration)}


def _interval(flows, values):
    families = sorted({name for battle, _ in flows for name in battle.families})
    rosters = sorted({roster for battle, _ in flows for roster in battle.roster_groups})
    family_ids = {f: i for i, f in enumerate(families)}
    roster_ids = {r: i for i, r in enumerate(rosters)}
    fi = np.array([[family_ids[f] for f in b.families] for b, _ in flows])
    ri = np.array([[roster_ids[r] for r in b.roster_groups] for b, _ in flows])
    rng = np.random.default_rng(DESIGN['bootstrap_seed'])
    draws = []
    for _ in range(DESIGN['bootstrap_draws']):
        fw = rng.multinomial(len(families), np.full(len(families), 1/len(families)))
        rw = rng.multinomial(len(rosters), np.full(len(rosters), 1/len(rosters)))
        weight = fw[fi[:, 0]]*fw[fi[:, 1]]*rw[ri[:, 0]]*rw[ri[:, 1]]
        if weight.sum():
            draws.append(float(np.average(values, weights=weight)))
    require(len(draws) >= DESIGN['bootstrap_draws']*.90, 'Too few supported crossed bootstrap draws')
    lower, upper = np.quantile(draws, [.025, .975]).tolist()
    return {'mean': float(values.mean()), 'lower95': lower, 'upper95': upper, 'draws': len(draws)}


def run(out, source, early_day, late_day, expected_sha):
    started = time.perf_counter()
    deadline = started+DESIGN['max_wall_seconds']
    out = fresh_output(out)
    info = archive.strict_json(source/'arena-index.json')
    revision = archive.strict_json(source/'model-revision.json')
    released = revision['commit']['committer']['date']
    require(released[:10] < early_day < late_day and len(expected_sha) == 64, 'Archive dates must follow the pinned model')
    weights_path = source/f'opponent_preview_top500_reg{REGULATION.compact}.pt'
    require(file_hash(weights_path) == expected_sha, 'Published preview weight hash changed')
    metadata = {row['day']: row for row in info['days']}
    day_paths = {day: source/f'{day}.jsonl.gz' for day in (early_day, late_day)}
    require(all(file_hash(path) == metadata[day]['sha256'] and path.stat().st_size == metadata[day]['bytes']
                for day, path in day_paths.items()), 'Published Arena day hash or size changed')
    bot_source = source/'arena-bots.json'
    bots = {b['id']: _family(b) for b in archive.strict_json(bot_source)['bots']}
    _, _, proposal, _ = assets()
    dex = archive.strict_json(archive.checked(proposal['dex']))
    species = {row['id']: row['base_species'] for row in dex['species']}
    out.mkdir(parents=True)
    plan = out/'plan.json'
    write_json(plan, {'design': DESIGN, 'regulation': REGULATION.doubles_format, 'revision': revision['sha'],
                      'revision_time': released, 'head': 'unordered lead pair', 'weights': binding(weights_path),
                      'bot_catalog': binding(bot_source), 'archive_index': binding(source/'arena-index.json'),
                      'episode_dates': {'frequency_fit': early_day, 'test': late_day},
                      'days': {day: binding(path) for day, path in day_paths.items()}, 'dex': proposal['dex'],
                      'source': binding(Path(__file__)), 'downstream_rule': 'positive lower bound on paired log-loss gain',
                      'grouping': 'public author, or public bot name without its declared version; base-species roster',
                      'project_panel_games': 0})
    days, coverage = {}, {}
    for day, path in day_paths.items():
        days[day], coverage[day] = _day(path, metadata[day], bots, species, deadline)
    train, test, split = _split(days[early_day], days[late_day])
    split_path = out/'split.json'
    write_json(split_path, split | {'train_ids': [b.number for b in train], 'test_ids': [b.number for b in test]})
    torch.set_num_threads(1)
    weights = torch.load(weights_path, weights_only=True, map_location='cpu')
    flows, model, baseline, our_unknown, foe_unknown = _predict(weights, test, train)
    labels = np.array([b.leads[s] for b, s in flows])
    index = (np.arange(len(labels)), labels)
    lift = np.log(model[index])-np.log(baseline[index])
    require(np.isfinite(lift).all(), 'Nonfinite held-out prediction')
    interval = _interval(flows, lift)
    families = {name: [i for i, (b, side) in enumerate(flows) if b.families[side] == name] for name in split['held_families']}
    by_family = {name: {'examples': len(rows), 'model': _scores(model[rows], labels[rows]),
                        'frequency': _scores(baseline[rows], labels[rows])} for name, rows in families.items() if rows}
    path = out/'report.json'
    write_json(path, {'plan': binding(plan), 'split': binding(split_path), 'coverage': coverage, 'fit_games': len(train),
                      'test_games': len(test), 'test_lead_labels': len(labels), 'model': _scores(model, labels),
                      'frequency': _scores(baseline, labels), 'paired_nll_gain': interval, 'by_bot_family': by_family,
                      'unknown_species_fraction': {'target_roster': our_unknown, 'other_roster': foe_unknown},
                      'eligible_for_downstream_experiment': interval['lower95'] > 0,
                      'time_utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': time.perf_counter()-started})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--early', required=True)
    parser.add_argument('--late', required=True)
    parser.add_argument('--weights-sha256', required=True)
    args = parser.parse_args()
    print(run(args.out, args.source, args.early, args.late, args.weights_sha256), flush=True)
