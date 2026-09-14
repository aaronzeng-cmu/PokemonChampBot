"""Current-regulation switch and derived identifiers."""

from __future__ import annotations

import json
from pathlib import Path

from config.regulation import (
    CHAMPIONS_FORMAT_YEAR,
    CURRENT_REGULATION,
    REGULATION,
    is_authoritative_regulation,
    normalize_regulation_code,
    path_matches_current_regulation,
)
from config.settings import (
    AUTHORITATIVE_REGULATION,
    BATTLE_FORMAT,
    DEX_CACHE_PATH,
    OPPONENT_CSV_CACHE,
    PIKALYTICS_META_PATH,
    RAW_LOGS_DIR,
    ROOT_DIR,
    SINGLES_BATTLE_FORMAT,
    SINGLES_RAW_LOGS_DIR,
    TEAM_PATH,
)


def test_settings_follow_the_regulation_switch() -> None:
    assert AUTHORITATIVE_REGULATION == CURRENT_REGULATION == REGULATION.code
    assert BATTLE_FORMAT == REGULATION.doubles_format
    assert SINGLES_BATTLE_FORMAT == REGULATION.singles_format
    assert TEAM_PATH == ROOT_DIR / "teams" / REGULATION.team_filename
    assert RAW_LOGS_DIR == ROOT_DIR / "data" / "raw_logs" / REGULATION.slug
    assert SINGLES_RAW_LOGS_DIR == ROOT_DIR / "data" / "raw_logs_singles" / REGULATION.slug
    assert PIKALYTICS_META_PATH.name == REGULATION.pikalytics_filename
    assert DEX_CACHE_PATH.name == REGULATION.dex_filename
    assert OPPONENT_CSV_CACHE.name == REGULATION.opponent_csv_filename


def test_showdown_pin_matches_current_doubles_format() -> None:
    pin = json.loads(
        (ROOT_DIR / "config" / "simulator" / "pokemon_showdown.json").read_text(
            encoding="utf-8"
        )
    )
    assert pin["format_id"] == BATTLE_FORMAT


def test_normalize_and_gate_accept_common_aliases() -> None:
    assert normalize_regulation_code("M-C") == "MC"
    assert normalize_regulation_code("reg_mc") == "MC"
    assert normalize_regulation_code("regmc") == "MC"
    assert is_authoritative_regulation(CURRENT_REGULATION)
    assert is_authoritative_regulation(REGULATION.display)
    assert is_authoritative_regulation(REGULATION.slug)
    other = "MA" if CURRENT_REGULATION != "MA" else "MB"
    assert not is_authoritative_regulation(other)
    assert path_matches_current_regulation(BATTLE_FORMAT)
    assert path_matches_current_regulation(DEX_CACHE_PATH)
    assert CHAMPIONS_FORMAT_YEAR == REGULATION.year


def test_derived_ids_use_the_regulation_slug() -> None:
    assert REGULATION.lookahead_estimator_id.startswith(f"{REGULATION.slug}_")
    assert REGULATION.live_execution_status == f"current_{REGULATION.compact}_candidate"
    assert Path(REGULATION.team_filename).suffix == ".txt"
