import hashlib
import io
import json
from pathlib import Path

import pytest
from stable_baselines3.common.logger import HumanOutputFormat

from src.doubles.rl.league import (
    LeagueManifest,
    LeagueMember,
    LeagueSampler,
    MatchStats,
    PayoffTable,
    PromotionConfig,
    evaluate_promotion,
    metric_member_label,
    score_confidence_interval,
)
from src.doubles.rl.league_opponents import fresh_account_configuration


def test_fresh_league_account_name_ignores_seeded_rng(monkeypatch) -> None:
    monkeypatch.setattr("src.doubles.rl.league_opponents.secrets.token_hex", lambda _n: "a1b2c3")

    account = fresh_account_configuration("LeagueCandidateLongName")

    assert account.username == "LeagueCandi a1b2c3"
    assert len(account.username) == 18
    assert account.password is None
from src.doubles.teams.team_pool import candidate_team_path, load_agent_team
from poke_env.teambuilder import Teambuilder
from poke_env.data import to_id_str
from src.core.data.roster_profile import roster_species_key


def _manifest(*, sampler: str = "pfsp") -> LeagueManifest:
    return LeagueManifest(
        league_id="test",
        sampler=sampler,
        members=[
            LeagueMember(
                "parent", "bc", "parent", checkpoint="parent.pt", team_mode="mirror"
            ),
            LeagueMember("hard", "max_damage", "exploiter"),
            LeagueMember("guard", "random", "guardrail"),
        ],
        promotion=PromotionConfig(
            min_games_per_member=2,
            parent_win_rate=0.55,
            guardrail_win_rate=0.50,
            overall_win_rate=0.50,
        ),
    )


def test_manifest_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "league.json"
    expected = _manifest()
    expected.save(path)
    actual = LeagueManifest.load(path)
    assert actual == expected


def test_manifest_requires_exactly_one_parent() -> None:
    manifest = _manifest()
    manifest.members[0] = LeagueMember("history", "bc", "historical", "old.pt")
    with pytest.raises(ValueError, match="exactly one parent"):
        manifest.validate()


def test_pfsp_prioritizes_opponents_the_candidate_loses_to() -> None:
    manifest = _manifest()
    payoffs = PayoffTable()
    for _ in range(10):
        payoffs.record("candidate", "parent", "win")
        payoffs.record("candidate", "hard", "loss")
    weights = LeagueSampler(
        manifest, payoffs, candidate_id="candidate", seed=7
    ).weights()
    assert weights[1] > weights[0]
    assert weights[0] > 0


def test_balanced_sampler_equalizes_policy_kinds_before_member_weights() -> None:
    manifest = _manifest()
    sampler = LeagueSampler(manifest, PayoffTable(), candidate_id="candidate", seed=7)
    selected = [sampler.sample_balanced_by_kind() for _ in range(9)]
    counts = {kind: sum(member.kind == kind for member in selected) for kind in {"bc", "max_damage", "random"}}
    assert counts == {"bc": 3, "max_damage": 3, "random": 3}
    assert sampler.kind_counts == counts


def test_sampler_policy_kind_filter_excludes_guardrails() -> None:
    manifest = _manifest()
    sampler = LeagueSampler(
        manifest,
        PayoffTable(),
        candidate_id="candidate",
        seed=7,
        allowed_policy_kinds=("bc", "max_damage"),
    )
    selected = [sampler.sample() for _ in range(40)]
    assert {member.kind for member in selected} <= {"bc", "max_damage"}
    assert sampler.allowed_policy_kinds == ("bc", "max_damage")


def test_sampler_rejects_empty_policy_kind_filter() -> None:
    with pytest.raises(ValueError, match="selected no league members"):
        LeagueSampler(
            _manifest(),
            PayoffTable(),
            candidate_id="candidate",
            allowed_policy_kinds=("ppo",),
        )


def test_payoff_table_persists_counts(tmp_path: Path) -> None:
    path = tmp_path / "payoffs.json"
    payoffs = PayoffTable()
    payoffs.record("candidate", "parent", "win")
    payoffs.record("candidate", "parent", "draw")
    payoffs.save(path)
    stats = PayoffTable.load(path).stats("candidate", "parent")
    assert (stats.wins, stats.losses, stats.draws) == (1, 0, 1)
    assert stats.score == pytest.approx(0.75)


def test_score_confidence_interval_reflects_small_matchup_sample() -> None:
    low, high = score_confidence_interval(MatchStats(wins=1, losses=1))
    assert 0.0 <= low < 0.5 < high <= 1.0


def test_promotion_requires_coverage_and_all_named_gates() -> None:
    manifest = _manifest()
    payoffs = PayoffTable()
    for opponent in ("parent", "hard", "guard"):
        payoffs.record("candidate", opponent, "win")
    first = evaluate_promotion(manifest, payoffs, "candidate")
    assert not first.promoted
    assert any("1/2 games" in reason for reason in first.reasons)

    for opponent in ("parent", "hard", "guard"):
        payoffs.record("candidate", opponent, "win")
    second = evaluate_promotion(manifest, payoffs, "candidate")
    assert second.promoted
    assert second.overall_win_rate == 1.0


def test_parent_gate_can_fail_despite_good_overall_score() -> None:
    manifest = _manifest()
    payoffs = PayoffTable()
    for result in ("loss", "win"):
        payoffs.record("candidate", "parent", result)
    for opponent in ("hard", "guard"):
        payoffs.record("candidate", opponent, "win")
        payoffs.record("candidate", opponent, "win")
    decision = evaluate_promotion(manifest, payoffs, "candidate")
    assert not decision.promoted
    assert any("parent score" in reason for reason in decision.reasons)


def test_long_snapshot_ids_produce_distinct_console_safe_metrics() -> None:
    first = metric_member_label("v2b_league_smoke_01_steps_2048")
    second = metric_member_label("v2b_league_smoke_01_steps_4096")
    assert first != second
    assert len(first) <= 24
    assert len(second) <= 24

    # Stable-Baselines3 previously truncated _score and _games to the same
    # 36-character console key and raised during the final log dump.
    output = io.StringIO()
    formatter = HumanOutputFormat(output, max_length=36)
    values = {
        f"league/{first}_score": 0.75,
        f"league/{first}_games": 20,
        f"league/{second}_score": 0.50,
        f"league/{second}_games": 10,
    }
    formatter.write(values, {key: () for key in values}, step=4096)
    rendered = output.getvalue()
    assert first in rendered
    assert second in rendered


def test_candidate_team_path_prefers_explicit_then_checkpoint_contract(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "candidate.zip"
    checkpoint.write_bytes(b"checkpoint")
    recorded = tmp_path / "recorded.txt"
    recorded.write_text("recorded", encoding="utf-8")
    explicit = tmp_path / "explicit.txt"
    explicit.write_text("explicit", encoding="utf-8")
    checkpoint.with_suffix(".json").write_text(
        json.dumps({"behavior_contract": {"team": str(recorded)}}),
        encoding="utf-8",
    )

    assert candidate_team_path(checkpoint) == recorded
    assert candidate_team_path(checkpoint, explicit) == explicit


def test_candidate_team_path_prefers_promoted_metadata_over_evaluation_report(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "promoted.zip"
    checkpoint.write_bytes(b"checkpoint")
    recorded = tmp_path / "live-team.txt"
    recorded.write_text("live team", encoding="utf-8")
    checkpoint.with_suffix(".json").write_text(
        json.dumps({"candidate_id": "evaluation-only"}), encoding="utf-8"
    )
    checkpoint.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "behavior_contract": {
                    "team": str(recorded),
                    "team_sha256": hashlib.sha256(recorded.read_bytes()).hexdigest(),
                }
            }
        ),
        encoding="utf-8",
    )

    assert candidate_team_path(checkpoint) == recorded


def test_champions_live_showdown_team_matches_live_profile_roster() -> None:
    root = Path(__file__).resolve().parents[1]
    team_path = root / "teams" / "champions_live_team.txt"
    profile = json.loads(
        (root / "teams" / "champions_live_team.json").read_text(encoding="utf-8")
    )
    mons = Teambuilder.parse_showdown_team(load_agent_team(team_path))

    assert [roster_species_key(mon.species or mon.nickname) for mon in mons] == [
        roster_species_key(row["species"]) for row in profile["pokemon"]
    ]
    assert [[to_id_str(move) for move in mon.moves] for mon in mons] == [
        row["moves"] for row in profile["pokemon"]
    ]
    assert [to_id_str(mon.ability) for mon in mons] == [
        row["ability"] for row in profile["pokemon"]
    ]
    assert [to_id_str(mon.item) for mon in mons] == [
        row["item"] for row in profile["pokemon"]
    ]
    assert [mon.evs[0] for mon in mons] == [24, 8, 32, 21, 32, 18]
    assert all(sum(mon.evs) == 66 for mon in mons)
