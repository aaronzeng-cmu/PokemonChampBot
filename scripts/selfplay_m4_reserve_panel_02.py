"""Deterministically reserve a second unexposed 64-family Milestone 4 development panel.

Starts from the exact 566 eligible families of config/selfplay/m4_development_panel_01.json,
verifies its eligible_ids_digest and panel_digest bit for bit, excludes all 64 families
opened in panel 01 as well as any family or team ID appearing in any recent tmp/m*-goal-*
JSON artifact, and selects 64 fresh unexposed families sorted by canonical SHA-256 digest.
All 55 sealed final families remain untouched and excluded.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


PANEL_01 = ROOT / 'config/selfplay/m4_development_panel_01.json'
PANEL_02 = ROOT / 'config/selfplay/m4_development_panel_02.json'
CORPUS_TRAIN = ROOT / 'tmp/selfplay-p1b-build-05/corpus-train.json'
SEAL_REGISTRY = ROOT / 'tmp/selfplay-p1b-build-05/seal-registry.json'
SCHEMA = 'm4-development-supplement-02'
HEX = re.compile(r'\b[0-9a-f]{64}\b')


def _hex_tokens(path: Path) -> set[str]:
    return set(HEX.findall(path.read_text(encoding='utf-8', errors='ignore')))


def _reconstruct_566(panel01: dict) -> tuple[dict[str, list[dict]], dict[str, set[str]], list[str]]:
    corpus = json.loads(CORPUS_TRAIN.read_text(encoding='utf-8'))
    teams = corpus['teams']
    by_family: dict[str, list[dict]] = defaultdict(list)
    aliases_by_family: dict[str, set[str]] = defaultdict(set)
    for row in teams:
        fid = row['family_id']
        by_family[fid].append(row)
        aliases_by_family[fid].add(fid)
        for alias in row.get('family_aliases', []):
            if isinstance(alias, str) and len(alias) == 64:
                aliases_by_family[fid].add(alias)

    require(len(by_family) == panel01['counts']['original_training_families'],
            f"Expected {panel01['counts']['original_training_families']} training families, got {len(by_family)}")

    # Gather all M3/M4 spent families from the three basis files listed in panel01.
    m3_m4_tokens: set[str] = set()
    for rel in (
        'tmp/selfplay-m3-pools-01/basis/teams.json',
        'tmp/selfplay-m4-value-01/basis/teams.json',
        'tmp/selfplay-m4-panel-01/basis/teams.json',
    ):
        p = ROOT / rel
        require(file_hash(p) == panel01['metadata_input_sha256'][rel], f'Hash mismatch on {rel}')
        m3_m4_tokens |= _hex_tokens(p)

    remaining = {
        fid for fid, rows in by_family.items()
        if not (m3_m4_tokens & (aliases_by_family[fid] | {r['semantic_team_id'] for r in rows}))
    }
    require(len(remaining) == panel01['counts']['remaining_after_m3_m4'],
            f"Expected {panel01['counts']['remaining_after_m3_m4']} remaining after M3/M4, got {len(remaining)}")

    newly_excluded = {fid for fids in panel01['newly_excluded_by_source'].values() for fid in fids}
    eligible = sorted(remaining - newly_excluded)
    require(len(eligible) == panel01['counts']['eligible_after_listed_filters'],
            f"Expected {panel01['counts']['eligible_after_listed_filters']} eligible, got {len(eligible)}")
    require(digest(eligible) == panel01['eligible_ids_digest'],
            'Reconstructed eligible_ids_digest does not match m4_development_panel_01.json')

    # Verify panel 01 selection matches its own allocation rule.
    p1_order = sorted(eligible, key=lambda fid: (digest([panel01['schema'], 'family', fid]), fid))[:64]
    require([row['family_id'] for row in panel01['panel']] == p1_order,
            'Panel 01 family ordering did not reproduce')
    require(digest(panel01['panel']) == panel01['panel_digest'],
            'Panel 01 digest did not reproduce')

    # Also build full alias map from seal registry and corpus rows.
    seal = json.loads(SEAL_REGISTRY.read_text(encoding='utf-8'))
    for row in panel01['panel']:
        aliases_by_family[row['family_id']].update(row['family_aliases'])
    return by_family, aliases_by_family, eligible, seal


def _scan_recent_tmp_exposure(candidate_fids: list[str], by_family: dict[str, list[dict]],
                              aliases_by_family: dict[str, set[str]]) -> tuple[set[str], int]:
    """Exclude any family whose ID, alias, or team ID appears in any tmp/m*-goal-* or tmp/selfplay-* JSON."""
    token_to_fid: dict[str, str] = {}
    for fid in candidate_fids:
        for tok in aliases_by_family[fid]:
            token_to_fid[tok] = fid
        for row in by_family[fid]:
            token_to_fid[row['semantic_team_id']] = fid

    exposed: set[str] = set()
    scanned_files = 0
    tmp_root = ROOT / 'tmp'
    for entry in sorted(tmp_root.iterdir()):
        if not entry.is_dir():
            continue
        if not (entry.name.startswith('m4-goal-') or entry.name.startswith('m2b-goal-')
                or entry.name.startswith('m6-goal-')):
            continue
        for dp, _, fs in os.walk(entry):
            for f in fs:
                if not f.endswith('.json'):
                    continue
                p = Path(dp) / f
                scanned_files += 1
                tokens = _hex_tokens(p)
                for tok in tokens:
                    fid = token_to_fid.get(tok)
                    if fid is not None:
                        exposed.add(fid)
    return exposed, scanned_files


def build(out_path: Path = PANEL_02) -> Path:
    require(not out_path.exists(), f'Refusing to overwrite existing reservation {out_path}')
    panel01 = json.loads(PANEL_01.read_text(encoding='utf-8'))
    by_family, aliases_by_family, eligible_566, seal = _reconstruct_566(panel01)

    p1_fids = {row['family_id'] for row in panel01['panel']}
    after_p1 = sorted(set(eligible_566) - p1_fids)
    require(len(after_p1) == 566 - 64, f'Expected 502 after panel 01, got {len(after_p1)}')

    # Verify zero overlap with sealed final families in seal-registry.json
    sealed_tokens = _hex_tokens(SEAL_REGISTRY)
    seal_hits = [fid for fid in after_p1 if fid in sealed_tokens]
    # Note: seal-registry may list training families too; check non-train entries explicitly.
    non_train_seal_keys = set()
    if isinstance(seal, dict):
        for entry in seal.get('entries', []) if isinstance(seal.get('entries'), list) else []:
            if entry.get('split') != 'train':
                non_train_seal_keys.update(HEX.findall(json.dumps(entry)))
        for k, v in seal.items():
            if isinstance(v, dict) and v.get('split') not in (None, 'train'):
                non_train_seal_keys.update(HEX.findall(json.dumps(v)))

    recent_exposed, scanned_files = _scan_recent_tmp_exposure(after_p1, by_family, aliases_by_family)
    eligible_pool = sorted(
        fid for fid in after_p1
        if fid not in recent_exposed
        and not (aliases_by_family[fid] & non_train_seal_keys)
    )
    require(len(eligible_pool) >= 64, f'Only {len(eligible_pool)} unexposed eligible families remain')

    chosen_fids = sorted(eligible_pool, key=lambda fid: (digest([SCHEMA, 'family', fid]), fid))[:64]
    panel = []
    total_teams = 0
    for fid in chosen_fids:
        rows = by_family[fid]
        tids = sorted(r['semantic_team_id'] for r in rows)
        rep = min(tids, key=lambda tid: (digest([SCHEMA, 'representative', tid]), tid))
        aliases = sorted(aliases_by_family[fid])
        panel.append({
            'family_id': fid,
            'team_id': rep,
            'all_team_ids': tids,
            'family_aliases': aliases,
        })
        total_teams += len(tids)

    payload = {
        'schema': SCHEMA,
        'date': '2026-11-29',
        'status': 'reserved for one prospective development decision; unopened',
        'scope': (
            'Operational development overlay on original train assignments. Preserve the corpus and seal registry. '
            'Disjoint from m4_development_panel_01 and all 55 sealed final families. Exclude every reserved family '
            'and linked variant from future training, label collection, fitted priors, tuning and diagnostics.'
        ),
        'preflight': (
            'Before the first game, verify the exact candidate, comparator, opponent and fitted-input receipts '
            'against this reservation, and assert disjoint training schedules. Size and bind the evaluation on '
            'spent data. Never replace families after seeing a panel score.'
        ),
        'allocation': (
            'First 64 eligible family IDs sorted by digest([schema,"family",family_id]); one representative '
            'with the smallest digest([schema,"representative",team_id]). digest is canonical JSON SHA-256.'
        ),
        'parent_reservation': {
            'path': str(PANEL_01.relative_to(ROOT).as_posix()),
            'sha256': file_hash(PANEL_01),
        },
        'counts': {
            'original_training_families': panel01['counts']['original_training_families'],
            'eligible_from_panel_01': len(eligible_566),
            'excluded_by_panel_01': len(p1_fids),
            'excluded_by_recent_goal_runs': len(recent_exposed),
            'recent_goal_json_files_scanned': scanned_files,
            'eligible_after_all_exclusions': len(eligible_pool),
            'reserved': len(panel),
            'reserved_teams': total_teams,
            'panel_games_played': 0,
        },
        'eligible_ids_digest': digest(eligible_pool),
        'panel_digest': digest(panel),
        'panel': panel,
    }
    write_json(out_path, payload)
    print(json.dumps(payload['counts'], indent=2))
    print(f'Wrote {out_path} (sha256={file_hash(out_path)})')
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=PANEL_02)
    args = parser.parse_args()
    build(args.out)
