"""Independent passive audit and fresh-process cold replay for Milestone 6 SlotV2 confirmation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_occupied_confirmation import OPENING, add_final_scope  # noqa: E402
from scripts.selfplay_occupied_reference_audit import audit_arm  # noqa: E402
from scripts.selfplay_occupied_reference_bench import OPPONENTS  # noqa: E402
from scripts.selfplay_occupied_targets import _analysis  # noqa: E402
from scripts.selfplay_slot_v2_confirmation import final_panel  # noqa: E402
from scripts.selfplay_slot_v2_reference_bench import (  # noqa: E402
    behavior_version,
    load_frozen_slot_v2,
    play_slot_v2,
)
from src.doubles.selfplay import archival_contract as archive, experiment_storage as storage, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


def run(out: Path, confirm_dir: Path) -> Path:
    started = time.perf_counter()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    fast_path.enable()

    report_path = confirm_dir / 'report.json'
    report = archive.strict_json(report_path)
    plan = archive.strict_json(archive.checked(report['plan']))
    opening = archive.strict_json(archive.checked(report['opening']))
    require(opening['plan'] == report['plan'] and Path(opening['output']) == confirm_dir.resolve()
            and opening['families_exposed'] == 55, 'Opening ledger mismatch')

    parent, dex, corpora, work, pin = settings()
    device = plan['artifact']['device']
    prospective = archive.strict_json(archive.checked(plan['inputs']['prospective']))
    prospective_plan = archive.strict_json(archive.checked(prospective['plan']))
    final, teams = final_panel(archive.checked(plan['inputs']['exposure']), work, prospective_plan)
    require(teams == plan['teams'], 'Final panel teams changed')
    work = add_final_scope(work, final, teams)
    corpora = corpora | {'final': final}

    pk, model, layout, _, ckpt_path = load_frozen_slot_v2(archive.checked(prospective_plan['candidate_report']), device)
    require(behavior_version(model) == plan['artifact']['policy']
            and binding(ckpt_path) == plan['artifact']['checkpoint'], 'Frozen artifact mismatch')

    out = fresh_output(out)
    out.mkdir(parents=True)

    rebuilt_stats = {}
    outcomes = Counter()
    total_games = 0
    replayed_games = 0
    replayed_decisions = 0
    max_lp_diff = 0.0
    max_v_diff = 0.0
    replays = {}

    for name in OPPONENTS:
        raw = archive.strict_json(archive.checked(report['scores'][name]))
        rebuilt = {}
        replays[name] = {}
        folder = out / name
        folder.mkdir()
        for seed, rows in plan['rows'][name].items():
            rebuilt[seed] = {}
            scope = confirm_dir / name / seed
            for arm_key, subdir in (('filtered', 'slot_v2'), ('p3bs', 'p3bs')):
                receipt = raw[seed][arm_key]
                records, counts = audit_arm(scope / subdir / 'games', rows, receipt, target=None, helper=None)
                rebuilt[seed][arm_key] = {'scores': receipt['scores']}
                total_games += counts['games']
                outcomes[f'{name}:{subdir}:wins'] += counts['wins']
                outcomes[f'{name}:{subdir}:draws'] += counts['draws']
                outcomes[f'{name}:{subdir}:losses'] += counts['losses']

                if subdir == 'slot_v2':
                    # Fresh-process cold replay of 1 CTS + 1 OTS battle per ancestry & opponent (18 battles total).
                    sample = [next(r for r in rows if r['mode'] == mode) for mode in ('cts', 'ots')]
                    res = play_slot_v2(folder / seed, sample, work, pin, corpora, dex, name, started + 600,
                                       pk=pk, model=model, layout=layout, purpose='final')
                    restored = storage.checked_index(folder / seed / 'games', sample)
                    orig_by_id = {rec['id']: rec for rec in records}
                    orig_games = storage.read_batch(scope / subdir / 'games', sample, [orig_by_id[r['id']] for r in sample])
                    repl_games = storage.read_batch(folder / seed / 'games', sample, restored)
                    for rec, og, rg in zip(restored, orig_games, repl_games, strict=True):
                        orig = orig_by_id[rec['id']]
                        require(rec['semantic_sha256'] == orig['semantic_sha256']
                                and rec['rewards'] == orig['rewards']
                                and rec['boundaries'] == orig['boundaries']
                                and rec['actor_decisions'] == orig['actor_decisions'],
                                f'Cold replay mismatch on {name}/{seed}/id={rec["id"]}')
                        for side in (0, 1):
                            for a, b in zip(og['trajectories'][side], rg['trajectories'][side], strict=True):
                                require(a['candidate'] == b['candidate'] and a['phase'] == b['phase']
                                        and a['policy_version'] == b['policy_version'], 'Cold replay decision mismatch')
                                max_lp_diff = max(max_lp_diff, abs(float(a['old_log_probability']) - float(b['old_log_probability'])))
                                max_v_diff = max(max_v_diff, abs(float(a['old_value']) - float(b['old_value'])))
                                replayed_decisions += 1
                    replays[name][seed] = res['index']
                    replayed_games += len(sample)

        opp_plan = {'teams': teams, 'rows': plan['rows'][name], 'design': plan['design']}
        rebuilt_stats[name] = _analysis(rebuilt, opp_plan)

    require(rebuilt_stats == report['stats'], 'Audited stats differ from confirmation report')
    require(total_games == report['final_family_games'] == 13200, f'Expected 13200 games, audited {total_games}')
    require(max_lp_diff < 1e-4 and max_v_diff < 1e-4, f'Numerical drift exceeded 1e-4: lp={max_lp_diff}, v={max_v_diff}')

    planned = plan['design']
    gates = {
        'primary_absolute': rebuilt_stats['heuristic']['candidate']['lower95'] > planned['minimum_primary_lower'],
        'primary_paired': rebuilt_stats['heuristic']['paired']['lower95'] > planned['minimum_paired_lower'],
        'variant_secondary': rebuilt_stats['variant']['paired']['lower95'] >= planned['secondary_lower'],
        'helper_secondary': rebuilt_stats['helper']['paired']['lower95'] >= planned['secondary_lower'],
    }
    require(gates == report['gates'] and report['confirmed'] is all(gates.values()), 'Confirmation gates mismatch')

    audit_path = out / 'audit.json'
    write_json(audit_path, {
        'confirmation_report': binding(report_path),
        'plan': report['plan'],
        'opening': report['opening'],
        'audited_games': total_games,
        'replayed_games': replayed_games,
        'replayed_decisions': replayed_decisions,
        'max_log_prob_diff': max_lp_diff,
        'max_value_diff': max_v_diff,
        'replays': replays,
        'outcomes': dict(outcomes),
        'stats': rebuilt_stats,
        'gates': gates,
        'confirmed': all(gates.values()),
        'wall_seconds': time.perf_counter() - started,
    })
    print(f'PASS: audited all {total_games} final-panel games + cold-replayed {replayed_games} battles '
          f'({replayed_decisions} decisions, max_lp_diff={max_lp_diff:.2e}, max_v_diff={max_v_diff:.2e}); '
          f'confirmed={all(gates.values())}', flush=True)
    return audit_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--confirm-dir', type=Path, default=ROOT / 'tmp/m6-goal-slot-v2-confirm-01')
    args = parser.parse_args()
    print(run(args.out, args.confirm_dir), flush=True)
