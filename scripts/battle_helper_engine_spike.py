#!/usr/bin/env python
"""Champions mechanics compatibility spike: evidence for the engine choice.

The plan calls for a spike before polishing anything, comparing the calculator
against the pinned Showdown Champions implementation. This script produces that
evidence as a JSON report:

1. **Stat system.** The Champions formula is exhaustively compared with the
   simulator's own ``statModify`` across every base stat in the dex and every
   legal stat point count, and the classic-EV bridge (``8*points - 4``) is checked
   the same way.
2. **Damage and Speed.** Every reviewed board in the reference fixture is rebuilt
   through the production path and compared roll for roll.
3. **Coverage.** How much of the format's move and item space is calculable
   without a live battle context, and how much is explicitly flagged instead.

Run it after changing the pinned checkout, the regulation, or the engine::

    conda activate PokemonChampBot
    python scripts/battle_helper_engine_spike.py --report

The report lands in an ignored data path; the numbers in it are what should be
quoted in the handoff rather than a claim of "validated".
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import _path_setup  # noqa: F401

from config.settings import BATTLE_FORMAT, BATTLE_HELPER_DIR

REFERENCE_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "battle_helper" / "reference_expected.json"
BOARDS_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "battle_helper" / "reference_boards.json"


def check_stat_system(reference: dict) -> dict:
    from src.battle_helper.stats import champions_stat, classic_stat, points_to_classic_evs

    rows = reference["stat_reference"]["rows"]
    mismatches: list[dict] = []
    bridge_mismatches: list[dict] = []
    for base, points, hp, neutral, raised, lowered in rows:
        expected = {
            "hp": champions_stat(base, points, stat="hp"),
            "neutral": champions_stat(base, points, stat="atk", nature="serious"),
            "raised": champions_stat(base, points, stat="atk", nature="adamant"),
            "lowered": champions_stat(base, points, stat="atk", nature="modest"),
        }
        actual = {"hp": hp, "neutral": neutral, "raised": raised, "lowered": lowered}
        if expected != actual:
            mismatches.append({"base": base, "points": points, "expected": expected, "simulator": actual})
        evs = points_to_classic_evs(points)
        if classic_stat(base, evs, stat="atk", nature="adamant") != raised:
            bridge_mismatches.append({"base": base, "points": points, "evs": evs})

    return {
        "rows_checked": len(rows),
        "formula_mismatches": mismatches[:10],
        "formula_mismatch_count": len(mismatches),
        "classic_ev_bridge_mismatches": bridge_mismatches[:10],
        "classic_ev_bridge_mismatch_count": len(bridge_mismatches),
        "conclusion": (
            "Champions stats reduce to base + points + 75 (HP) / +20 (other) with a truncated "
            "nature multiplier, and equal the cartridge level-50 formula at 8*points-4 EVs."
        ),
    }


def check_boards(reference: dict) -> dict:
    from src.battle_helper.dex import get_dex
    from src.battle_helper.engine import ChampionsEngine

    if shutil.which("node") is None:
        return {"ok": False, "detail": "node is not on PATH"}

    # Reuse the differential harness the tests use so the spike and the suite
    # cannot disagree about how a board is rebuilt.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from test_battle_helper_engine import _conditions, _entities  # type: ignore
    from src.battle_helper.engine import build_context_payload

    dex = get_dex()
    engine = ChampionsEngine()
    definitions = json.loads(BOARDS_PATH.read_text(encoding="utf-8"))["boards"]
    expected = {entry["board_id"]: entry for entry in reference["boards"]}

    boards: list[dict] = []
    total_ladders = 0
    total_mismatches = 0
    latencies: list[float] = []
    try:
        for definition in definitions:
            entities, actives = _entities(definition)
            payload, unsupported = build_context_payload(
                entities,
                actives={side: ids[:2] for side, ids in actives.items()},
                conditions=_conditions(definition),
                format_id=dex.format_id,
            )
            started = time.perf_counter()
            context = engine.create_context(payload)
            queries = [
                {
                    "query_id": query["query_id"],
                    "attacker": query["attacker"],
                    "target": query["target"],
                    "move": query["move"],
                    "spread_hit": query.get("spread_hit"),
                }
                for query in definition.get("queries") or ()
            ]
            results = {entry["query_id"]: entry for entry in engine.damage(context["context_id"], queries)}
            speeds = engine.speed(context["context_id"])
            latencies.append((time.perf_counter() - started) * 1000.0)

            reference_board = expected[definition["board_id"]]
            mismatches = []
            for entry in reference_board["damage"]:
                actual = results[entry["query_id"]]
                crit = next(
                    query.get("crit", False)
                    for query in definition["queries"]
                    if query["query_id"] == entry["query_id"]
                )
                rolls = actual["crit_rolls"] if crit else actual["rolls"]
                total_ladders += 1
                if rolls != entry["rolls"]:
                    mismatches.append({"query_id": entry["query_id"], "simulator": entry["rolls"], "engine": rolls})
            for entity_id, entry in reference_board["speeds"].items():
                actual = speeds["speeds"][entity_id]
                if any(actual[key] != entry[key] for key in ("stored_spe", "effective_spe", "action_speed")):
                    mismatches.append({"speed": entity_id, "simulator": entry, "engine": actual})
            total_mismatches += len(mismatches)
            engine.release_context(context["context_id"])
            boards.append(
                {
                    "board_id": definition["board_id"],
                    "ladders": len(reference_board["damage"]),
                    "mismatches": mismatches,
                    "context_unsupported": list(unsupported),
                    "warnings": list(context.get("warnings") or ()),
                }
            )
    finally:
        engine.close()

    return {
        "ok": total_mismatches == 0,
        "boards": boards,
        "ladders_checked": total_ladders,
        "mismatch_count": total_mismatches,
        "context_plus_queries_ms": {
            "max": max(latencies) if latencies else None,
            "mean": (sum(latencies) / len(latencies)) if latencies else None,
        },
    }


def check_coverage() -> dict:
    from src.battle_helper.dex import get_dex

    dex = get_dex()
    moves = dex.all_moves
    legal = {key: entry for key, entry in moves.items() if not entry.get("is_nonstandard")}
    damaging = {key: entry for key, entry in legal.items() if entry.get("category") in ("Physical", "Special")}
    context_dependent = {
        key: entry
        for key, entry in damaging.items()
        if entry.get("has_base_power_callback") or entry.get("has_damage_callback")
    }
    multihit = {key: entry for key, entry in damaging.items() if entry.get("multihit")}
    return {
        "moves_total": len(moves),
        "moves_legal_in_format": len(legal),
        "damaging_moves": len(damaging),
        "damaging_moves_needing_live_context": len(context_dependent),
        "damaging_moves_multihit": len(multihit),
        "note": (
            "Variable-power and fixed-damage moves are calculated inside a live battle "
            "context, and reported with a note rather than from static base power. "
            "Multi-hit ladders describe one hit."
        ),
        "species_legal": sum(1 for entry in dex.all_species.values() if not entry.get("is_nonstandard")),
    }


def check_in_game_stats() -> dict:
    """Compare the stat formula with in-game displayed values.

    The Champions Battle Data API shows each species at zero investment and a
    neutral nature, which under the Champions formula is exactly ``base + 75`` for
    HP and ``base + 20`` otherwise. This is the only currently automatable check
    against the *game* rather than against the simulator.
    """
    from src.battle_helper.dex import get_dex
    from src.battle_helper.providers.champions_battle_data import (
        cross_check_base_stats,
        load_champions_battle_data,
    )

    provider = load_champions_battle_data()
    if provider is None:
        return {
            "ok": None,
            "detail": "no in-game usage cache; run scripts/fetch_champions_battle_data.py",
        }
    result = cross_check_base_stats(provider, get_dex())
    return {
        "ok": result["mismatch_count"] == 0,
        "source": provider.label(),
        "season": provider.season,
        "regulation_confirmed": provider.regulation_confirmed,
        "note": (
            "Zero-investment baseline only. It does not cover nature rounding or "
            "invested spreads, which still need screenshot-confirmed stat screens."
        ),
        **result,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true", help="write the report to the ignored data path")
    parser.add_argument("--skip-boards", action="store_true", help="stat system and coverage only")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not REFERENCE_PATH.is_file():
        print(f"error: reference fixture missing: {REFERENCE_PATH}")
        return 2
    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))

    report = {
        "format_id": BATTLE_FORMAT,
        "engine": "pinned pokemon-showdown Champions simulator via tools/champions_engine/engine_worker.js",
        "engine_selection_rationale": (
            "Champions replaces the stat formula and edits moves, items and abilities. "
            "@smogon/calc ships no Champions data layer, so it would need a patch that would "
            "then have to be validated against this same checkout. Driving the simulator makes "
            "the reference and the engine one artifact."
        ),
        "reference_provenance": reference.get("provenance", {}),
        "stat_system": check_stat_system(reference),
        "in_game_stat_check": check_in_game_stats(),
        "coverage": check_coverage(),
    }
    if not args.skip_boards:
        report["boards"] = check_boards(reference)

    ok = (
        report["stat_system"]["formula_mismatch_count"] == 0
        and report["stat_system"]["classic_ev_bridge_mismatch_count"] == 0
        and report["in_game_stat_check"]["ok"] is not False
        and report.get("boards", {"ok": True})["ok"]
    )
    report["ok"] = ok
    print(json.dumps(report, indent=2))
    if args.report:
        BATTLE_HELPER_DIR.mkdir(parents=True, exist_ok=True)
        path = BATTLE_HELPER_DIR / "engine_spike_report.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
