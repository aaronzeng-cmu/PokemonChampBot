import pytest

from scripts.report_selfplay_preview_study import complete_summary


def test_release_preserves_the_frozen_rule_and_recomputed_selector_scores():
    scores = {'selector': {'score': .55, 'interval': {'mean': .02}, 'paired': {1: 1}}, 'decision': 'stop'}
    pin = {'path': 'rule.json', 'sha256': 'sample'}
    original = {'selector': pin, 'decision': 'stop'}
    result = complete_summary(scores, pin, original)
    assert result == scores | {'selector_rule': pin}
    with pytest.raises(ValueError, match='disagree'):
        complete_summary(scores, pin, original | {'decision':'advance'})
