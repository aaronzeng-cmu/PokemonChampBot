from collections import Counter

import pytest

from src.doubles.selfplay.evaluation_schedule import mirrored_contexts


def test_mirror_changes_only_the_policy_assignment():
    rows = mirrored_contexts(52, 'evaluation', [f'team-{i}' for i in range(9)], 4)
    assert rows == mirrored_contexts(52, 'evaluation', [f'team-{i}' for i in range(9)], 4)
    assert len({r['context_id'] for r in rows}) == len(rows) == 72
    assert len({tuple(r['seed']) for r in rows}) == 36
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        assert (first['learner_side'], second['learner_side']) == (0, 1)
        assert {k: v for k, v in first.items() if k not in {'learner_side', 'id', 'context_id'}} == {
            k: v for k, v in second.items() if k not in {'learner_side', 'id', 'context_id'}}


def test_mirror_schedule_balances_the_team_role_and_sheet():
    rows = mirrored_contexts(87, 'evaluation', [f'team-{i}' for i in range(9)], 4)
    groups = Counter((r['teams'][r['learner_side']], r['mode'], r['learner_side']) for r in rows)
    assert len(groups) == 9*2*2
    assert set(groups.values()) == {2}
    assert all(r['teams'][0] != r['teams'][1] for r in rows)
    with pytest.raises(ValueError):
        mirrored_contexts(87, 'evaluation', ['a', 'b', 'a'], 2)
