from __future__ import annotations

import torch

from src.core.model.preview_model import (
    rank_doubles_preview_slots,
    species_ids_from_teams,
)


def test_joint_preview_decoder_requires_leads_to_be_brought() -> None:
    # Slots 1/2 lead well, but slot 2 has catastrophically weak bring evidence.
    # The old sequential decoder selected 1/2 anyway; constrained joint MAP uses
    # slot 3 as the second lead and produces one coherent bring-four set.
    lead_logits = torch.tensor([9.0, 8.0, 7.0, 0.0, 0.0, 0.0])
    brought_logits = torch.tensor([5.0, -20.0, 5.0, 4.0, 3.0, 2.0])

    ranked = rank_doubles_preview_slots(lead_logits, brought_logits, top_k=2)

    assert ranked[0].slots[:2] == (1, 3)
    assert len(set(ranked[0].slots)) == 4
    assert ranked[0].score >= ranked[1].score


def test_unknown_preview_species_uses_padding_token() -> None:
    ids = species_ids_from_teams(
        ["sinistcha", "unknown", "", "none"],
        ["unknown"],
    )

    assert ids.shape == (1, 12)
    assert ids[0, 0].item() != 0
    assert ids[0, 1:6].tolist() == [0, 0, 0, 0, 0]
    assert ids[0, 6:].tolist() == [0, 0, 0, 0, 0, 0]
