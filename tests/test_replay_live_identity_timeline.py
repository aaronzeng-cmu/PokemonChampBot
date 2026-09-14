from scripts.replay_live_identity_timeline import _audit_shadow_lifecycle


def test_lifecycle_marks_rearmed_window_without_progress_as_duplicate():
    records = [
        {"kind": "decision", "decision_index": 1},
        {"kind": "board"},
        {
            "kind": "decision_rearmed",
            "decision_index": 1,
            "reason": "active_identity_change",
        },
        {"kind": "decision", "decision_index": 2},
    ]

    report = _audit_shadow_lifecycle(records)

    assert report["duplicate_suspect_count"] == 1
    assert report["duplicate_suspects"][0]["decision_index"] == 2


def test_lifecycle_rejects_exact_label_with_unresolved_target():
    records = [
        {"kind": "decision", "decision_index": 1},
        {
            "kind": "manual_action_label",
            "decision_index": 1,
            "label": "exact",
            "board_valid": True,
            "reasons": [],
            "actions_reconstructed": [
                {"kind": "move", "target_resolved": False}
            ],
        },
        {"kind": "decision", "decision_index": 2},
    ]

    report = _audit_shadow_lifecycle(records)

    assert report["invalid_exact_count"] == 1
    assert report["invalid_exact_labels"][0]["decision_index"] == 1


def test_lifecycle_records_events_after_a_label_in_same_window():
    records = [
        {"kind": "decision", "decision_index": 1},
        {
            "kind": "manual_action_label",
            "decision_index": 1,
            "label": "partial",
            "board_valid": True,
            "reasons": [],
        },
        {
            "kind": "log",
            "applied": True,
            "event": {"type": "move"},
        },
        {"kind": "decision", "decision_index": 2},
    ]

    report = _audit_shadow_lifecycle(records)

    assert report["labels_with_post_label_events_count"] == 1
