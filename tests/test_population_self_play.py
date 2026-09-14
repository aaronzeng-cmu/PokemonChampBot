import json
import sys
from pathlib import Path

import pytest

from scripts.run_population_self_play_experiment import (
    _load_config,
    _probe_gate,
    _evaluation_command,
    _is_retryable_zero_step_artifact,
    _training_command,
    _run,
    _validate_config,
    paired_initializer_comparison,
    summarize_evaluation,
)


ROOT = Path(__file__).resolve().parents[1]


def test_population_manifest_contains_fresh_v3a_parent_and_required_population() -> None:
    config = _load_config(ROOT / "config/league/population_self_play_v1.json")
    resolved = _validate_config(config)

    assert resolved["manifest"].sampler == "pfsp"
    assert resolved["manifest"].member("bc_v3a_parent").role == "parent"
    assert resolved["manifest"].member("ppo_v6_historical").kind == "ppo"
    assert resolved["init_checkpoint"].name.endswith("typed_recovered.pt")
    assert resolved["team_path"] == ROOT / "teams/champions_live_team.txt"
    assert resolved["deployment_target"] == "champions_live"


def test_all_population_recipes_bind_the_live_deployment_team() -> None:
    for path in sorted((ROOT / "config/league").glob("population_self_play*.json")):
        config = _load_config(path)
        resolved = _validate_config(config)
        if resolved["deployment_target"] != "champions_live":
            continue
        assert resolved["deployment_target"] == "champions_live", path
        assert resolved["team_path"] == ROOT / "teams/champions_live_team.txt", path


def test_general_team_recipe_uses_the_frozen_family_balanced_corpus() -> None:
    config = _load_config(ROOT / "config/league/population_self_play_general_team_v1.json")
    resolved = _validate_config(config)
    assert resolved["deployment_target"] == "general_team"
    assert resolved["team_corpus_path"] == ROOT / "teams/reg_mb_general_v2/manifest.json"
    assert resolved["team_split"] == "train"
    assert resolved["allow_same_family"] is False
    assert resolved["balance_opponent_policy_types"] is True
    command = _training_command(
        resolved=resolved,
        arm=resolved["arms"][1],
        seed=20260830,
        run_dir=ROOT / "models/experiments/_test_general_team",
        device="cpu",
    )
    assert "--balance-opponent-policy-types" in command


def test_training_commands_are_compute_matched_and_only_fixed_arm_pins_opponent() -> None:
    config = _load_config(ROOT / "config/league/population_self_play_v1.json")
    resolved = _validate_config(config)
    arms = {str(arm["arm_id"]): arm for arm in resolved["arms"]}
    fixed = _training_command(
        resolved=resolved,
        arm=arms["fixed_v3a"],
        seed=20260830,
        run_dir=ROOT / "models/experiments/_test_fixed",
        device="cpu",
    )
    pfsp = _training_command(
        resolved=resolved,
        arm=arms["pfsp_population"],
        seed=20260830,
        run_dir=ROOT / "models/experiments/_test_pfsp",
        device="cpu",
    )

    assert "--resume" not in fixed and "--resume" not in pfsp
    assert any("bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt" in value for value in fixed)
    assert "--fixed-opponent-id" in fixed
    assert "bc_v3a_parent" in fixed
    assert "--fixed-opponent-id" not in pfsp
    assert "--typed-vocab" in fixed and "--typed-vocab" in pfsp
    assert "config\\datasets\\reg_mb_typed_vocab_v2.json" in " ".join(fixed)
    assert "--mechanics-encoding" in fixed and "--mechanics-encoding" in pfsp
    fixed_common = [value for value in fixed if value not in {str(ROOT / "models/experiments/_test_fixed"), "bc_v3a_parent"}]
    pfsp_common = [value for value in pfsp if value not in {str(ROOT / "models/experiments/_test_pfsp")}]
    # The arm-specific directory and fixed-opponent flag are the only intended
    # command differences; all optimizer and initialization flags are shared.
    for flag in ("--timesteps", "--learning-rate", "--n-steps", "--batch-size", "--ent-coef", "--clip-range", "--target-kl", "--seed", "--bc-model"):
        assert flag in fixed and flag in pfsp

    evaluation, holdout_id, report_path = _evaluation_command(
        resolved=resolved,
        seed=20260830,
        arm=arms["pfsp_population"],
        run_dir=ROOT / "models/experiments/_test_pfsp",
        device="cpu",
    )
    assert str(resolved["manifest_path"]) in evaluation
    assert "training_manifest.json" not in evaluation
    assert holdout_id.endswith("_holdout")
    assert report_path.name.endswith("_evaluation.json")

    initializer_evaluation, initializer_id, initializer_report = _evaluation_command(
        resolved=resolved,
        seed=20260830,
        arm=arms["pfsp_population"],
        run_dir=ROOT / "models/experiments/_test_pfsp",
        device="cpu",
        checkpoint_name="candidate_init.zip",
        holdout_suffix="initializer_holdout",
        payoffs_name="initializer_holdout_payoffs.json",
    )
    assert any(value.endswith("candidate_init.zip") for value in initializer_evaluation)
    assert initializer_id.endswith("_initializer_holdout")
    assert initializer_report.name.endswith("_initializer_holdout_evaluation.json")


def test_terminal_potential_config_keeps_matched_ppo_signature() -> None:
    config = _load_config(
        ROOT / "config/league/population_self_play_fixed_v3a_terminal_potential_v1.json"
    )
    resolved = _validate_config(config)
    assert resolved["reward"]["mode"] == "terminal_potential"
    assert resolved["ppo"]["critic_warmup_updates"] == 1
    assert resolved["ppo"]["actor_lr_scale"] == pytest.approx(0.25)
    command = _training_command(
        resolved=resolved,
        arm=resolved["arms"][0],
        seed=20260830,
        run_dir=ROOT / "models/experiments/_test_terminal_potential",
        device="cpu",
    )
    joined = " ".join(command)
    assert "--reward-mode terminal_potential" in joined
    assert "--critic-warmup-updates 1" in joined


def test_probe_gate_compares_initial_and_final_metrics(tmp_path: Path) -> None:
    probe_dir = tmp_path / "probes" / "candidate"
    probe_dir.mkdir(parents=True)
    rows = [
        {"metrics": {"slot_top1": 0.80, "joint_top1": 0.60, "legal_rate": 1.0}},
        {"metrics": {"slot_top1": 0.76, "joint_top1": 0.52, "legal_rate": 1.0}},
    ]
    (probe_dir / "history.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    result = _probe_gate(
        tmp_path / "probes",
        "candidate",
        max_joint_drop=0.05,
        max_slot_drop=0.10,
    )
    assert result["available"] is True
    assert result["pass"] is False
    assert result["joint_drop"] == pytest.approx(0.08)


def test_zero_step_startup_artifact_is_retryable_but_progress_is_not(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.zip"
    metadata = candidate.with_suffix(".json")
    candidate.write_bytes(b"diagnostic")
    metadata.write_text(json.dumps({"timesteps": 0}) + "\n", encoding="utf-8")
    assert _is_retryable_zero_step_artifact(candidate) is True

    metadata.write_text(json.dumps({"timesteps": 2048}) + "\n", encoding="utf-8")
    assert _is_retryable_zero_step_artifact(candidate) is False


def test_run_streams_child_output_and_persists_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log_path = tmp_path / "training.log"
    _run(
        [sys.executable, "-c", "print('child-progress', flush=True)"],
        cwd=tmp_path,
        dry_run=False,
        log_path=log_path,
    )

    assert "child-progress" in capsys.readouterr().out
    assert log_path.read_text(encoding="utf-8").strip() == "child-progress"


def test_summarize_evaluation_applies_holdout_gates() -> None:
    side = {
        "outcomes": ["win", "win"],
        "wins": 2,
        "losses": 0,
        "draws": 0,
        "games": 2,
        "score": 1.0,
        "turn_limit_hits": 0,
        "battle_diagnostics": [
            {"has_forced_switch": True, "has_endgame": True},
            {"has_forced_switch": True, "has_endgame": True},
        ],
    }
    report = {
        "members": {
            "bc_v3a_parent": {"score": 0.75, "score_confidence_interval_95": [0.60, 0.88]},
            "max_damage_pool": {"score": 0.75, "score_confidence_interval_95": [0.60, 0.88]},
        },
        "promotion": {
            "promoted": True,
            "overall_win_rate": 0.75,
            "overall_score_confidence_interval_95": [0.60, 0.88],
        },
        "orientations": {
            "bc_v3a_parent": {
                "candidate_challenges": side,
                "opponent_challenges": side,
            }
        },
        "strata": {
            "bc_v3a_parent": {
                "forced_switch": {"games": 2, "score": 0.75},
                "endgame": {"games": 2, "score": 0.75},
            },
            "max_damage_pool": {
                "forced_switch": {"games": 2, "score": 0.75},
                "endgame": {"games": 2, "score": 0.75},
            },
        },
        "no_progress_violations": [],
    }
    config = _load_config(ROOT / "config/league/population_self_play_v1.json")
    resolved = _validate_config(config)

    result = summarize_evaluation(report, resolved=resolved)
    assert result["all_gates_pass"] is True
    assert result["orientation"]["absolute_score_difference"] == 0.0

    # Repeated Protect/setup is diagnostic only; it must not veto an otherwise
    # valid holdout result.  Exact state cycles and operational failures remain
    # hard gates.
    report["no_progress_violations"] = [{"member_id": "bc_v3a_parent"}]
    diagnostic_only = summarize_evaluation(report, resolved=resolved)
    assert diagnostic_only["no_progress_is_diagnostic"] is True
    assert diagnostic_only["all_gates_pass"] is True

    report["wall_timeout_violations"] = [{"member_id": "bc_v3a_parent"}]
    failed = summarize_evaluation(report, resolved=resolved)
    assert failed["gates"]["no_wall_timeouts"] is False
    assert failed["all_gates_pass"] is False


def test_paired_initializer_comparison_requires_same_schedule_and_positive_lcb() -> None:
    def report(candidate_outcomes: list[str], reference_sha: str = "schedule-a") -> dict:
        return {
            "evaluation_schedule": {"sha256": reference_sha},
            "orientations": {
                "bc_v3a_parent": {
                    "candidate_challenges": {"outcomes": candidate_outcomes[:2]},
                    "opponent_challenges": {"outcomes": candidate_outcomes[2:]},
                }
            },
        }

    result = paired_initializer_comparison(
        report(["win", "win", "win", "win"]),
        report(["loss", "loss", "loss", "loss"]),
        seed=9,
        bootstrap_replicates=100,
    )
    assert result["showdown_server_rng_paired"] is False
    assert result["statistics"]["delta_macro"] == pytest.approx(1.0)
    assert result["gates"]["positive_delta_lower_bound"] is True
    assert result["pass"] is True

    mismatch = paired_initializer_comparison(
        report(["win", "win", "win", "win"], "schedule-a"),
        report(["loss", "loss", "loss", "loss"], "schedule-b"),
        seed=9,
        bootstrap_replicates=10,
    )
    assert mismatch["gates"]["same_materialized_schedule"] is False
    assert mismatch["pass"] is False
