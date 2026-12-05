"""Independent receipt auditor for Milestone 5 OTS Bayesian Matrix Search evaluations.

Independently verifies:
1. SHA-256 hash of every arm's receipts/*.jsonl matches report.json.
2. Every scheduled game in every arm reached terminal phase with valid rewards, unique gid,
   and matching model_sha256 / config_sha256.
3. Exact recount of wins, draws, losses, mean score, rejections, move_turns, searched_turns,
   overrides, timeouts, and fallbacks matches report.json identically.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


ARMS = (
    'control_greedy_vs_sampled',
    'search_vs_policy_sampled',
    'search_vs_policy_greedy',
    'search_vs_heuristic_ots',
    'greedy_vs_heuristic_ots',
)


def audit_run(run_dir: Path) -> dict:
    report_path = run_dir / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    arm_audits = {}
    total_games = 0
    total_terminal = 0
    total_rejections = 0

    for arm in ARMS:
        entry = report[arm]
        rpath = Path(entry['receipts_file'])
        require(rpath.is_file(), f'Missing receipts file for {arm}: {rpath}')
        actual_sha = file_hash(rpath)
        require(actual_sha == entry['receipts_sha256'],
                f'Receipts SHA-256 mismatch for {arm}: {actual_sha} != {entry["receipts_sha256"]}')

        rows = [json.loads(line) for line in rpath.read_text(encoding='utf-8').splitlines() if line.strip()]
        gids = [r['gid'] for r in rows]
        require(len(gids) == len(set(gids)), f'Duplicate gids in {arm}')
        require(len(rows) == entry['total_games'], f'Game count mismatch in {arm}: {len(rows)} vs {entry["total_games"]}')

        expected_cfg_sha = 'policy_only' if arm in ('control_greedy_vs_sampled', 'greedy_vs_heuristic_ots') else report['config_sha256']
        wins = draws = losses = rej = moves = searched = overrides = timeouts = fallbacks = 0
        for r in rows:
            require(r['terminal'] is True, f'Non-terminal game in {arm}: {r["gid"]}')
            require(r['model_sha256'] == report['model_sha256'], f'Model SHA mismatch in {arm}/{r["gid"]}')
            require(r['config_sha256'] == expected_cfg_sha, f'Config SHA mismatch in {arm}/{r["gid"]}')
            ls = r['learner_side']
            expected_score = (float(r['rewards'][ls]) + 1.0) / 2.0
            require(abs(expected_score - float(r['score'])) < 1e-9,
                    f'Score/reward mismatch in {arm}/{r["gid"]}: {r["score"]} vs {expected_score}')
            require(len(r['decisions']) > 0, f'Empty decision log in {arm}/{r["gid"]}')
            if r['score'] == 1.0:
                wins += 1
            elif r['score'] == 0.5:
                draws += 1
            elif r['score'] == 0.0:
                losses += 1
            else:
                raise AssertionError(f'Unexpected score {r["score"]} in {arm}/{r["gid"]}')
            rej += int(r['rejections'])
            moves += int(r['move_turns'])
            searched += int(r['searched_turns'])
            overrides += int(r['overrides'])
            timeouts += int(r['timeouts'])
            fallbacks += int(r['fallbacks'])

        mean_recount = (wins + 0.5 * draws) / len(rows)
        require(abs(mean_recount - entry['mean']) < 1e-9, f'Mean mismatch in {arm}: {mean_recount} vs {entry["mean"]}')
        require(wins == entry['wins'] and draws == entry['draws'] and losses == entry['losses'], f'W/D/L mismatch in {arm}')
        require(rej == entry['rejections'], f'Rejections mismatch in {arm}')
        require(moves == entry['move_turns'] and searched == entry['searched_turns'], f'Turn counts mismatch in {arm}')
        require(overrides == entry['overrides'] and timeouts == entry['timeouts'] and fallbacks == entry['fallbacks'],
                f'Search telemetry mismatch in {arm}')

        total_games += len(rows)
        total_terminal += len(rows)
        total_rejections += rej
        arm_audits[arm] = {
            'games': len(rows),
            'terminal': len(rows),
            'wins': wins,
            'draws': draws,
            'losses': losses,
            'mean': mean_recount,
            'rejections': rej,
            'timeouts': timeouts,
            'fallbacks': fallbacks,
            'receipts_sha256': actual_sha,
            'verified': True,
        }

    require(total_games == report['total_games'] and total_terminal == report['total_terminal_games'],
            'Aggregate game totals mismatch')
    require(total_rejections == report['total_rejections'], 'Aggregate rejection total mismatch')

    return {
        'schema': 'm5-search-receipt-audit-v1',
        'run_dir': str(run_dir),
        'report_verdict': report['verdict'],
        'model_sha256': report['model_sha256'],
        'config_sha256': report['config_sha256'],
        'total_games_recounted': total_games,
        'total_terminal_recounted': total_terminal,
        'total_rejections_recounted': total_rejections,
        'arms': arm_audits,
        'all_passed': True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    res = audit_run(args.run_dir)
    out = args.out or (args.run_dir / 'audit-report.json')
    write_json(out, res)
    print(f'M5 RECEIPT AUDIT PASS | recounted={res["total_games_recounted"]} terminal games | '
          f'rejections={res["total_rejections_recounted"]} | verdict={res["report_verdict"]} -> {out}', flush=True)


if __name__ == '__main__':
    main()
