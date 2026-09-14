from __future__ import annotations

import json
from pathlib import Path

from scripts.compare_saved_live_policies import _load_contexts


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_load_contexts_keeps_last_exact_copy_and_skips_legacy(tmp_path: Path) -> None:
    path = tmp_path / "session_1" / "battles" / "battle_002" / "model_context.jsonl"
    exact_1 = {
        "report": {
            "decision_index": 3,
            "model_input": {"token_ids": [[1]], "slot_a_mask": [1], "slot_b_mask": [1]},
            "marker": "first",
        }
    }
    exact_2 = {
        "report": {
            "decision_index": 3,
            "model_input": {"token_ids": [[2]], "slot_a_mask": [1], "slot_b_mask": [1]},
            "marker": "last",
        }
    }
    _write_jsonl(path, [{"report": {"decision_index": 2}}, exact_1, exact_2])

    contexts, counts = _load_contexts(tmp_path)

    assert len(contexts) == 1
    assert contexts[0]["id"] == "session_1/battle_002/decision_003"
    assert contexts[0]["report"]["marker"] == "last"
    assert counts == {
        "raw_rows": 3,
        "skipped_without_exact_input": 1,
        "duplicate_exact_rows": 1,
    }
