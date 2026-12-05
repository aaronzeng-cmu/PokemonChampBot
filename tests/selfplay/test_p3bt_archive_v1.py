import pytest
from src.doubles.selfplay.p3bt_archive_v1 import assessment_status,validate_game


def test_passing_integrity_does_not_retroactively_pass_failure():
    r=assessment_status({'all_passive_checks':True})
    assert r['clean_shutdown_pass'] is False and r['original_campaign_success'] is False
    assert r['scientific_acceptance_issued'] is False
    assert r['scientific_status']=='provisional-resource-assurance-unresolved'
    assert r['original_finalization_allowed'] is False


@pytest.mark.parametrize('checks',[{}, {'raw_games':False},{'raw_games':1}])
def test_missing_failed_or_boolean_aliased_check_cannot_assess(checks):
    with pytest.raises(ValueError):assessment_status(checks)


@pytest.mark.parametrize('change',[{'complete':False},{'truncated':True},{'terminated':False}])
def test_partial_games_cannot_be_archived_as_complete(change):
    with pytest.raises(ValueError):validate_game(dict(complete=True,terminated=True,truncated=False,**{})|change,'version')
