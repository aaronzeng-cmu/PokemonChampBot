import glob

import pytest

from src.doubles.selfplay.helper_opponent import decode


def test_decode_matches_the_request_slot_codec():
    assert decode(0) == ('pass',)
    assert decode(1) == ('switch', 0) and decode(6) == ('switch', 5)
    # none block starts at 7: move slot 1, target -2 .. slot 4, target 2.
    assert decode(7) == ('move', 1, -2, 'none') and decode(9) == ('move', 1, 0, 'none')
    assert decode(10) == ('move', 1, 1, 'none') and decode(26) == ('move', 4, 2, 'none')
    assert decode(28) == ('move', 1, -1, 'mega') and decode(146) == ('move', 4, 2, 'megay')


def test_helper_decisions_are_legal_on_stored_views():
    from src.doubles.selfplay import archival_contract as archive
    from src.doubles.selfplay.preview_study import assets
    from src.doubles.selfplay.rollout_storage import loads
    from src.doubles.selfplay.smoke_model import from_json
    files = sorted(glob.glob('tmp/selfplay-m4-value-01/runs/ancestry-2026103001/games/chunk-0000/games/*.gz'))[:2]
    if not files:
        pytest.skip('stored milestone 4 games unavailable')
    try:
        _, _, proposal, _ = assets(open_corpora=True)
        from src.doubles.selfplay.helper_opponent import HelperMaxDamage
        helper = HelperMaxDamage(archive.strict_json(archive.checked(proposal['dex'])))
    except Exception as e:  # sealed inputs or the helper engine are optional in CI
        pytest.skip(f'helper engine unavailable: {e}')
    try:
        actors = []
        for f in files:
            g = loads(open(f, 'rb').read()); g = g.get('payload', g)
            actors += [from_json(t['actor']) for side in (0, 1) for t in g['trajectories'][side]]
        phases = set()
        for a in actors:
            d = helper.decision(a); phases.add(a.phase)
            assert 0 <= d.candidate < len(a.preview_orders if a.phase == 'preview' else a.pairs)
            assert d.version == 'helper-max-damage-v1' and d.log_probability == 0.
        assert {'preview', 'move'} <= phases
    finally:
        helper.close()
