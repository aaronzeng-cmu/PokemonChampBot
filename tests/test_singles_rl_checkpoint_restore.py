"""Verify pre-V3 Singles MaskablePPO checkpoints cold-restore cleanly with zero-init V3 embeddings."""
from __future__ import annotations

from pathlib import Path
import pytest

from src.singles.rl.checkpoints import DEFAULT_BEST_MODEL, load_singles_rl_checkpoint


@pytest.mark.skipif(not DEFAULT_BEST_MODEL.is_file(), reason="Singles RL best_model.zip not present")
def test_singles_rl_best_model_cold_restores_with_zero_v3_embeddings():
    model = load_singles_rl_checkpoint(DEFAULT_BEST_MODEL, device="cpu")
    sd = model.policy.state_dict()
    checked = [
        k for k in sd
        if k.endswith("within_frame_position_embedding.weight") or k.endswith("frame_age_embedding.weight")
    ]
    assert len(checked) >= 2
    for k in checked:
        assert float(sd[k].abs().max()) == 0.0, f"Expected zero-initialized pre-V3 embedding {k}"
