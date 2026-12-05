"""Verify Milestone 6 SlotV2 confirmation guardrails and exact seeded sampling contract."""
from __future__ import annotations

from pathlib import Path
import pytest

from scripts import selfplay_slot_v2_confirmation as m6
from src.doubles.selfplay.provenance import file_hash


def test_confirmation_refuses_reopening_once_opened(tmp_path):
    dummy = tmp_path / 'plan.json'
    dummy.write_text('{"schema": "dummy"}\n', encoding='utf-8')
    if m6.OPENING.exists():
        with pytest.raises(ValueError, match='already been opened'):
            m6.execute(tmp_path / 'out', dummy, file_hash(dummy))
    else:
        with pytest.raises(ValueError, match='approved exact plan SHA-256'):
            m6.execute(tmp_path / 'out', dummy, '0' * 64)
