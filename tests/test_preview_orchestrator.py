from types import SimpleNamespace

import pytest

from src.doubles.players.preview_orchestrator import (
    CoveragePreviewOrchestrator,
    FixedPreviewOrchestrator,
    PreviewOrchestrator,
)


def test_fixed_preview_selects_and_orders_first_four_slots() -> None:
    team = {
        str(index): SimpleNamespace(
            species=f"pokemon-{index}",
            _selected_in_teampreview=False,
        )
        for index in range(1, 7)
    }
    battle = SimpleNamespace(team=team)

    command = FixedPreviewOrchestrator().teampreview(battle)

    assert command == "/team 1234"
    assert [mon._selected_in_teampreview for mon in team.values()] == [
        True,
        True,
        True,
        True,
        False,
        False,
    ]


def test_fixed_preview_rejects_invalid_slot_sets() -> None:
    with pytest.raises(ValueError, match="four distinct slots"):
        FixedPreviewOrchestrator((1, 1, 2, 3))


def test_coverage_preview_is_tag_deterministic_and_uses_all_six_slots() -> None:
    preview = CoveragePreviewOrchestrator(seed=7)
    used: set[int] = set()
    omitted: set[int] = set()
    for index in range(60):
        team = {
            str(slot): SimpleNamespace(_selected_in_teampreview=False)
            for slot in range(1, 7)
        }
        battle = SimpleNamespace(team=team, battle_tag=f"battle-{index}")
        first = preview.slots_for(battle)
        second = preview.slots_for(battle)
        assert first == second
        assert len(first) == 4
        assert len(set(first)) == 4
        used.update(first)
        omitted.update(set(range(1, 7)) - set(first))

    assert used == set(range(1, 7))
    assert omitted == set(range(1, 7))


def test_model_preview_fallback_is_counted_for_promotion_gates(tmp_path) -> None:
    team = {
        str(index): SimpleNamespace(
            base_species=f"pokemon-{index}",
            _selected_in_teampreview=False,
        )
        for index in range(1, 7)
    }
    battle = SimpleNamespace(
        team=team,
        opponent_team=team,
        battle_tag="preview-fallback",
        format="gen9vgc2026regg",
    )
    preview = PreviewOrchestrator(
        model_path=tmp_path / "missing.pt",
        random_seed=3,
    )

    command = preview.teampreview(battle)
    diagnostics = preview.diagnostics()

    assert command.startswith("/team ")
    assert diagnostics["model_loaded"] is False
    assert diagnostics["calls"] == 1
    assert diagnostics["fallbacks"] == 1
    assert diagnostics["last_error"] == "model_unavailable"
