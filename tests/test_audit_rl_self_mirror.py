from scripts.audit_rl_self_mirror import _summary


def test_summary_separates_challenger_orientations() -> None:
    records = [
        {
            "candidate_challenges": True,
            "candidate_role": "p1",
            "turns": 5,
            "outcome": "win",
        },
        {
            "candidate_challenges": False,
            "candidate_role": "p2",
            "turns": 7,
            "outcome": "loss",
        },
    ]

    summary = _summary(records)

    assert summary["candidate_challenges"]["wins"] == 1
    assert summary["candidate_challenges"]["roles"] == {"p1": 1, "p2": 0}
    assert summary["mirror_challenges"]["losses"] == 1
    assert summary["mirror_challenges"]["mean_turns"] == 7.0
