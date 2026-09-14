from pathlib import Path

from src.doubles.rl.evaluation_schedule import (
    build_evaluation_schedule,
    load_evaluation_schedule,
    save_evaluation_schedule,
)
from src.doubles.rl.league import LeagueManifest
from src.doubles.players.preview_orchestrator import CoveragePreviewOrchestrator


ROOT = Path(__file__).resolve().parents[1]


def test_materialized_schedule_round_trip_is_seed_stable(tmp_path: Path) -> None:
    manifest = LeagueManifest.load(ROOT / "config/league/reg_mb_population_self_play_v1.json")
    first = build_evaluation_schedule(manifest, battles_per_member=2, seed=123)
    second = build_evaluation_schedule(manifest, battles_per_member=2, seed=123)
    assert first["team_schedule"] == second["team_schedule"]
    assert first["policy_seeds"] == second["policy_seeds"]
    assert first["orientations"] == ["candidate_challenges", "opponent_challenges"]

    path = tmp_path / "schedule.json"
    save_evaluation_schedule(first, path)
    loaded = load_evaluation_schedule(path, manifest, battles_per_member=2)
    assert loaded["sha256"] == first["sha256"]


def test_schedule_rejects_manifest_mismatch(tmp_path: Path) -> None:
    manifest = LeagueManifest.load(ROOT / "config/league/reg_mb_population_self_play_v1.json")
    schedule = build_evaluation_schedule(manifest, battles_per_member=1, seed=3)
    path = tmp_path / "schedule.json"
    save_evaluation_schedule(schedule, path)
    other = LeagueManifest.load(ROOT / "config/league/reg_mb_population_self_play_v1.json")
    other.members = list(reversed(other.members))
    try:
        load_evaluation_schedule(path, other, battles_per_member=1)
    except ValueError as exc:
        assert "member list" in str(exc)
    else:
        raise AssertionError("manifest mismatch should be rejected")


def test_coverage_preview_ignores_server_generated_battle_tag() -> None:
    class _Mon:
        def __init__(self, species: str) -> None:
            self.base_species = species

    class _Battle:
        def __init__(self, tag: str) -> None:
            self.battle_tag = tag
            self.team = {str(i): _Mon(f"mon{i}") for i in range(6)}
            self.opponent_team = {str(i): _Mon(f"opp{i}") for i in range(6)}

    preview = CoveragePreviewOrchestrator(seed=9)
    assert preview.slots_for(_Battle("battle-a")) == preview.slots_for(_Battle("battle-b"))
