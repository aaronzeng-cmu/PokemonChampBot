from pathlib import Path

import pytest


def test_p3bo_manifest_keeps_the_admitted_three_seed_shape(tmp_path):
    """A new lineage takes the first P3BO slot, with its own parent row and fresh, disjoint training contexts."""
    import json
    import scripts.selfplay_lineage as L
    if not L.P3BO_RUN.exists():
        pytest.skip('archived P3BO run unavailable')
    parent = tmp_path/'p3bm'; parent.mkdir()
    (parent/'run-manifest.json').write_text(json.dumps({'seed':2099990101,'final_checkpoint':{'path':'x','sha256':'y'},
                                                        'parameters':'z'}))
    from src.doubles.selfplay import archival_contract as archive
    try:
        original = archive.manifest(Path(archive.manifest(L.P3BO_RUN)['proposal']['path']))
    except Exception as e:
        pytest.skip(f'sealed proposal unavailable: {e}')
    L.archive.manifest = lambda p, _real=archive.manifest: json.loads(Path(p).read_text()) if Path(p).parent == parent else _real(p)
    try:
        m, rm, sched = L.p3bo_manifest(2099990201, parent)
    finally:
        L.archive.manifest = archive.manifest
    d, o = m['design'], original['design']
    assert d['training_seeds'] == [2099990201]+o['training_seeds'][1:] and d['parent_seeds'] == [2099990101]+o['parent_seeds'][1:]
    assert [r['seed'] for r in m['parent_checkpoints'] if r['arm'] == 'latest'][0] == 2099990101
    assert not any(r['seed'] == o['parent_seeds'][0] for r in m['parent_checkpoints'])
    rows = sched['2099990201']['train']
    assert len(rows) == o['games_per_seed'] and len({r['context_id'] for r in rows}) == len(rows)
    old = json.loads(Path(archive.checked(original['schedule'])).read_text())
    assert not {r['context_id'] for r in rows} & {r['context_id'] for s in old.values() for r in s['train']}


def test_replication_panel_rotates_opponents_sides_and_modes():
    """Each owner meets 14-15 opposing families per lineage in all four side/mode cells, and all 25 across lineages."""
    from collections import defaultdict
    import scripts.selfplay_m4_replication as R
    ids = [f't{i}' for i in range(26)]; across = defaultdict(set)
    for lineage, seed in enumerate(R.flat(R.P3BS)):
        rows = R.eval_rows(seed, lineage, ids, 384, 'heuristic', 0); opp = defaultdict(set); cells = defaultdict(set)
        assert len({r['context_id'] for r in rows}) == 384
        for r in rows:
            s = r['learner_side']; own, other = r['teams'][s], r['teams'][1-s]
            assert own != other
            opp[own].add(other); cells[own].add((s, r['mode'])); across[own].add(other)
        assert min(len(v) for v in opp.values()) >= 14 and all(len(v) == 4 for v in cells.values())
    assert all(len(v) == 25 for v in across.values())
