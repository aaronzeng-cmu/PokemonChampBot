"""Post-battle modal recognition regressions."""

from src.cv_bridge.perception import PerceptionModule


def test_rank_up_reward_title_tolerates_punctuation_and_spacing():
    detect = PerceptionModule._is_rank_up_reward_text
    assert detect("Rank-Up Reward") is True
    assert detect("RANK UP   REWARD") is True
    assert detect("Great Ball Tier Rank 4") is False
    assert detect("Ranked Double Battle") is False


def test_title_screen_requires_start_and_champions_footer():
    detect = PerceptionModule._is_title_screen_text
    assert detect("START", "Ver. 1.1.5 Support ID: NLF9XDMN") is True
    assert detect("STURT", "Ver. 1.1.5 Support ID: NLF9XDMN") is True
    assert detect("START", "Pokemon / Nintendo / Creatures Inc.") is True
    assert detect("START", "") is False
    assert detect("", "Support ID: NLF9XDMN") is False
