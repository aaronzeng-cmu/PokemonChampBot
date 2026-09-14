from __future__ import annotations

from scripts.run_counterfactual_horizon_canary import _coverage, _snapshot_strata
from src.doubles.rl.counterfactual_strata import endgame_flags, snapshot_strata


def _source(source_hash: str, *, side: str = "p1", request_type: str = "move") -> dict:
    return {
        "source_state_hash": source_hash,
        "agent_side": side,
        "request_type": request_type,
        "force_switch": [request_type == "switch", False],
        "mask_slot0": [True] + [False] * 106,
        "mask_slot1": [True] + [False] * 106,
        "snapshot": {"sides": [{"pokemonLeft": 4}, {"pokemonLeft": 4}]},
    }


def _fork(source_hash: str, left: int, right: int, value: float | None, *, terminal: bool) -> dict:
    return {
        "source_state_hash": source_hash,
        "candidate": {"slot0": left, "slot1": right, "choice": "pass, pass"},
        "return_value": value,
        "terminal": terminal,
        "censored": not terminal,
    }


def _seeded_fork(
    source_hash: str,
    left: int,
    right: int,
    seed: int,
) -> dict:
    row = _fork(source_hash, left, right, 1.0, terminal=True)
    row["prng_seed"] = [seed, 0, 0, 0]
    row["opponent_policy_id"] = "frozen"
    return row


def test_coverage_groups_repeated_seeds_and_applies_rankability_gate() -> None:
    sources = [_source("s1"), _source("s2", side="p2")]
    forks = [
        _fork("s1", 1, 2, 1.0, terminal=True),
        _fork("s1", 1, 2, None, terminal=False),
        _fork("s1", 3, 4, -1.0, terminal=True),
        _fork("s2", 1, 2, 1.0, terminal=True),
        _fork("s2", 3, 4, 1.0, terminal=True),
    ]
    result = _coverage(sources, forks)
    assert result["action_groups"] == 4
    assert result["terminal_action_groups"] == 4
    assert result["rankable_source_states"] == 1
    assert result["gates"]["terminal_action_group_rate_pass"] is True
    assert result["gates"]["source_rankability_rate_pass"] is False


def test_coverage_reports_and_enforces_rare_slice_minimums() -> None:
    sources = [
        _source("forced", request_type="switch"),
        _source("endgame"),
    ]
    sources[1]["snapshot"] = {"sides": [{"pokemonLeft": 2}, {"pokemonLeft": 3}]}
    forks = [
        _fork("forced", 1, 2, 1.0, terminal=True),
        _fork("forced", 3, 4, -1.0, terminal=True),
        _fork("endgame", 1, 2, 1.0, terminal=True),
        _fork("endgame", 3, 4, -1.0, terminal=True),
    ]
    result = _coverage(
        sources,
        forks,
        minimums={
            "forced_switch_source_states": 2,
            "double_forced_switch_source_states": 1,
            "endgame_source_states": 2,
        },
    )
    assert result["forced_switch_slice"]["sample_minimum_met"] is False
    assert result["strata_slices"]["endgame"]["sample_minimum_met"] is False
    assert result["gates"]["minimum_sample_counts_pass"] is False
    assert result["gates"]["all_coverage_gates_pass"] is False


def test_voluntary_switch_request_is_not_forced_switch_stratum() -> None:
    source = _source("voluntary", request_type="switch")
    source["force_switch"] = [False, False]
    assert "single_forced_switch" not in _snapshot_strata(source)
    assert "double_forced_switch" not in _snapshot_strata(source)


def test_coverage_forced_slice_excludes_voluntary_switches() -> None:
    voluntary = _source("voluntary", request_type="switch")
    voluntary["force_switch"] = [False, False]
    forced = _source("forced", request_type="switch")
    forks = [
        _fork("voluntary", 1, 2, 1.0, terminal=True),
        _fork("voluntary", 3, 4, -1.0, terminal=True),
        _fork("forced", 1, 2, 1.0, terminal=True),
        _fork("forced", 3, 4, -1.0, terminal=True),
    ]
    result = _coverage(
        [voluntary, forced],
        forks,
        minimums={"forced_switch_source_states": 2},
    )
    assert result["forced_switch_slice"]["source_states"] == 1
    assert result["forced_switch_slice"]["sample_minimum_met"] is False


def test_snapshot_strata_covers_low_hp_speed_immunity_choice_and_uncertainty() -> None:
    source = _source("tactical")
    source["perception_belief"] = {"decision_confidence": 0.4}
    source["snapshot"] = {
        "sides": [
            {
                "id": "p1",
                "pokemonLeft": 4,
                "pokemon": [
                    {
                        "isActive": True,
                        "hp": 20,
                        "maxhp": 100,
                        "speed": 100,
                        "types": ["Normal"],
                        "item": "Choice Band",
                        "lastMoveUsed": "Tackle",
                        "moveSlots": [{"id": "tackle"}],
                    }
                ],
            },
            {
                "id": "p2",
                "pokemonLeft": 4,
                "pokemon": [
                    {
                        "isActive": True,
                        "hp": 100,
                        "maxhp": 100,
                        "speed": 105,
                        "types": ["Ghost"],
                        "moveSlots": [{"id": "shadowball"}],
                    }
                ],
            },
        ]
    }

    strata = _snapshot_strata(source)

    assert {
        "low_hp",
        "speed_order_sensitive",
        "type_immunity_present",
        "choice_lock",
        "uncertain_observation",
    } <= strata


def test_endgame_labels_distinguish_one_side_from_mutual() -> None:
    source = _source("endgame-labels")
    source["snapshot"] = {
        "sides": [
            {"id": "p1", "pokemonLeft": 2},
            {"id": "p2", "pokemonLeft": 4},
        ]
    }
    assert endgame_flags(source) == (True, False)
    strata = snapshot_strata(source)
    assert {"one_side_endgame", "endgame"} <= strata
    assert "mutual_endgame" not in strata

    source["snapshot"]["sides"][1]["pokemonLeft"] = 2
    assert endgame_flags(source) == (True, True)
    assert {"one_side_endgame", "mutual_endgame", "endgame"} <= snapshot_strata(source)


def test_coverage_requires_common_random_numbers_when_seeds_are_recorded() -> None:
    source = _source("paired")
    forks = [
        _seeded_fork("paired", 1, 2, 11),
        _seeded_fork("paired", 1, 2, 12),
        _seeded_fork("paired", 3, 4, 11),
        _seeded_fork("paired", 3, 4, 13),
    ]

    result = _coverage([source], forks, minimums={"terminal_seeds_per_action": 2})

    assert result["gates"]["common_random_numbers_pass"] is False
    assert result["common_random_numbers"]["mismatched_source_states"] == ["paired"]
    assert result["gates"]["terminal_seed_repeats_pass"] is True
