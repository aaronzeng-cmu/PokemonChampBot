"""Milestone 4 reserved-panel preflight (read-only; plays no game and reads no panel outcome).

The reservation (config/selfplay/m4_development_panel_01.json) requires, before any panel game, a check of the exact
candidate, comparator, opponent and fitted-input receipts against the reserved families. This scans every JSON
receipt of the nine replication lineages (P3BM, P3BO cohorts, teacher datasets, P3BS) and their teacher and control
arms, the stage proposals they bind, and the historical PPO team list, and asserts that no reserved team ID or
family alias appears in any of them. It also intersects each stage's team pool explicitly (P3BM's three teams, the
P3BO and P3BS train selections, and the historical 32 PPO teams of the teacher and control arms). Games, teacher
states and priors can only draw teams from those pools. Game files carry content hashes, not team IDs, so they are
covered through the pools rather than scanned.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
import scripts.selfplay_lineage as L  # noqa: E402

RESERVED = ROOT/'config/selfplay/m4_development_panel_01.json'; REP = ROOT/'tmp/selfplay-m4-replication-01'
PANEL_OPENING = ROOT/'tmp/selfplay-m4-development-supplement-01-opening.json'
HEX = re.compile(r'\b[0-9a-f]{64}\b')


def strings(text):
    return set(HEX.findall(text))


def scan(paths, banned):
    hits, n = {}, 0
    for p in paths:
        text = p.read_text(encoding='utf-8')
        found = strings(text) & banned; n += 1
        if found:
            hits[str(p.relative_to(ROOT))] = sorted(found)
    return hits, n


def walk(root):
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.endswith('.json'):
                yield Path(dp)/f


def target_rule_inputs(plan_path, banned, helper_plan=None):
    """Bind the portable rule's exact spent-family inputs, incumbents and opponents."""
    plan_path = Path(plan_path).resolve()
    plan = archive.strict_json(plan_path)
    require(plan['final_family_games'] == 0 and plan['learner_version'].startswith('actor-joint-heuristic-occupied-targets-v1:'),
            'Expected the spent-family occupied target rule')
    require(all(file_hash(ROOT/name) == expected for name, expected in plan['sources'].items()),
            'Target rule source changed since its screen')
    teacher_receipt = archive.checked(plan['teacher_probe'])
    teacher_plan_path = archive.checked(archive.strict_json(teacher_receipt)['plan'])
    teacher_plan = archive.strict_json(teacher_plan_path)
    reference = archive.checked(teacher_plan['reference_plan'])
    paths = [plan_path, teacher_receipt, teacher_plan_path, reference, archive.checked(plan['basis'])]
    if plan.get('previous_screen') is not None:
        screen = archive.checked(plan['previous_screen'])
        previous = archive.strict_json(screen)
        prior_plan = archive.checked(previous['plan'])
        require(archive.strict_json(prior_plan)['teams'] == plan['teams'], 'Rule lineage changed its spent teams')
        paths.extend([screen, prior_plan, *map(archive.checked, previous['scores'].values())])
    helper = None
    if helper_plan is not None:
        helper_plan = Path(helper_plan).resolve()
        recheck = archive.strict_json(helper_plan)
        require(recheck['primary_plan'] == binding(plan_path) and recheck['teams'] == plan['teams']
                and recheck['rows'] == plan['rows'] and recheck['incumbent'] == plan['incumbent']
                and recheck['learner_version'] == plan['learner_version'] and recheck['final_family_games'] == 0,
                'Independent recheck changed the rule, teams or comparison')
        require(all(file_hash(ROOT/name) == expected for name, expected in recheck['sources'].items()),
                'Independent recheck source changed')
        paths.extend([helper_plan, archive.checked(recheck['primary_score_receipt'])])
        helper = {'plan': binding(helper_plan), 'opponent': recheck['opponent'], 'sources': recheck['sources']}

    from src.doubles.selfplay.competence_assets import checkpoint_path
    checkpoints = {}
    for seed, receipt in plan['incumbent'].items():
        endpoint = checkpoint_path(int(seed), 'final')
        require(endpoint == archive.checked(receipt), 'Archived P3BS checkpoint changed')
        state = archive.manifest(endpoint)
        archive.checked(state['artifacts']['state.pt'])
        require(state['contract']['seed'] == int(seed) and state['cursor']['games'] == 1536,
                'Wrong P3BS comparator ancestry')
        paths.append(endpoint)
        checkpoints[seed] = receipt

    # The candidate and three heuristic opponents use actor observations and
    # public Dex facts. The P3BS fitted inputs are verified by the lineage scan.
    sources = {name: binding(ROOT/name) for name in (
        'src/doubles/selfplay/occupied_target_policy.py', 'src/doubles/selfplay/diverse_opponents.py',
        'src/doubles/selfplay/tactical_teacher.py', 'src/doubles/selfplay/helper_opponent.py',
        'scripts/selfplay_occupied_targets.py', 'scripts/selfplay_m4_capacity_battles.py')}
    hits, files = scan(paths, banned)
    return {'plan': binding(plan_path), 'candidate': plan['learner_version'], 'independent_recheck': helper,
            'checkpoints': checkpoints, 'sources': sources, 'paths': [binding(path) for path in paths],
            'files': files, 'hits': hits, 'clean': not hits}


def run(out, target_rule_plan=None, helper_plan=None):
    require(helper_plan is None or target_rule_plan is not None, 'Independent recheck needs the target rule plan')
    require(not PANEL_OPENING.exists(), 'The prospective development panel has been opened')
    out = fresh_output(out); out.mkdir(parents=True)
    d = json.loads(RESERVED.read_text(encoding='utf-8')); require(d['counts']['panel_games_played'] == 0, 'Panel already opened')
    teams = {t for r in d['panel'] for t in r['all_team_ids']}; fams = {a for r in d['panel'] for a in r['family_aliases']}
    require(len(teams) == d['counts']['reserved_teams'] and len(d['panel']) == d['counts']['reserved'], 'Reservation counts changed')
    banned = teams | fams
    p3bo_proposal = Path(archive.manifest(L.P3BO_RUN)['proposal']['path'])
    from src.doubles.selfplay.competence_assets import PROPOSAL
    proposals = [L.P3BM_PROPOSAL, p3bo_proposal, Path(PROPOSAL), L.P3BO_RUN, ROOT/'tmp/selfplay-m3-pools-01/basis/teams.json']
    receipts = sorted(set(walk(REP/'lineages')) | set(walk(REP/'arms')))
    h1, n1 = scan(proposals, banned); h2, n2 = scan(receipts, banned)
    t3 = json.loads(archive.checked(archive.manifest(ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']).read_text(encoding='utf-8'))
    pool_lists = {'p3bm_teams':archive.manifest(L.P3BM_PROPOSAL)['team_ids'],'p3bo_train':archive.manifest(p3bo_proposal)['pool']['selected']['train'],
                  'p3bs_train':archive.manifest(Path(PROPOSAL))['pool']['selected']['train'],'historical_ppo':t3['historical']}
    pools_check = {k:{'teams':len(v),'reserved_hits':sorted(set(v) & banned)} for k, v in pool_lists.items()}
    require(all(v['teams'] > 0 for v in pools_check.values()), 'Empty stage pool')
    # Positive control: the scanner does find IDs that the receipts are known to contain.
    pools = json.loads(archive.checked(archive.manifest(ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']).read_text(encoding='utf-8'))
    control, _ = scan([ROOT/'tmp/selfplay-m3-pools-01/basis/teams.json'], set(pools['historical'][:4]))
    require(control and len(next(iter(control.values()))) == 4, 'Scanner positive control failed')
    report = {'reservation':binding(RESERVED),'reserved_teams':len(teams),'reserved_aliases':len(fams),
              'proposals':{'files':n1,'hits':h1},'receipts':{'files':n2,'hits':h2},'pools':pools_check,
              'positive_control':'4 of 4 known historical IDs found','clean':not (h1 or h2 or any(v['reserved_hits'] for v in pools_check.values()))}
    if target_rule_plan is not None:
        exact = target_rule_inputs(target_rule_plan, banned, helper_plan)
        report['target_rule'] = exact
        report['clean'] = report['clean'] and exact['clean']
    write_json(out/'report.json', report)
    print(json.dumps({k:v for k, v in report.items() if k != 'reservation'}, indent=1)[:2000])
    return seal(out, {'schema':'m4-panel-preflight-v1','clean':report['clean'],'panel_games_played':0,'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', required=True, type=Path)
    p.add_argument('--target-rule-plan', type=Path)
    p.add_argument('--helper-plan', type=Path)
    args = p.parse_args()
    print(run(args.out, args.target_rule_plan, args.helper_plan))


if __name__ == '__main__':
    main()
