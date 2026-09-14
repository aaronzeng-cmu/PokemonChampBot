"""Compare the private direct tracker and policy tensors with truth and OCR.

This is an offline Milestone A.2 report.  It never mutates the production
tracker, promotes direct state authority, or invokes the action executor.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.cv_bridge.direct_tracker_ingest import (
    A2_FIELD_POLICY_VERSION,
    DirectTrackerShadowAdapter,
)


def _truth_payload(case: dict[str, Any]) -> dict[str, Any]:
    ocr = {}
    for slot, value in sorted(case["player_slots"].items()):
        ocr[f"player_slot_{slot}"] = {
            "species_id": value["species_id"],
            "name": value["species_id"],
            "hp": value["hp"],
            "max_hp": value["max_hp"],
            "hp_bar_present": True,
        }
    return {
        "state": case["state"],
        "battle_format": "doubles",
        "ocr": ocr,
    }


def _state_checks(
    actual: dict[str, Any] | None,
    case: dict[str, Any],
) -> list[dict[str, Any]]:
    checks = []
    actual_state = actual.get("state", {}) if isinstance(actual, dict) else {}
    actual_mons = actual_state.get("mons", {})
    for suffix, expected in sorted(case["player_slots"].items()):
        slot = f"p1{suffix}"
        mon = actual_mons.get(slot, {})
        for field, expected_value in expected.items():
            actual_value = mon.get("species" if field == "species_id" else field)
            checks.append({
                "slot": slot,
                "field": field,
                "expected": expected_value,
                "actual": actual_value,
                "available": field in mon or (
                    field == "species_id" and "species" in mon
                ),
                "passed": actual_value == expected_value,
            })
    actual_ui = actual_state.get("ui_state")
    checks.append({
        "slot": None,
        "field": "ui_state",
        "expected": case["state"],
        "actual": actual_ui,
        "available": actual_ui is not None,
        "passed": actual_ui == case["state"],
    })
    return checks


def _tensor_comparison(
    actual: dict[str, Any] | None,
    expected: dict[str, Any],
) -> dict[str, Any]:
    actual_policy = actual.get("policy") if isinstance(actual, dict) else None
    expected_policy = expected["policy"]
    if not isinstance(actual_policy, dict):
        return {
            "available": False,
            "shape": None,
            "expected_shape": expected_policy["observation_shape"],
            "exact": False,
            "differing_values": None,
            "total_values": int(np.prod(expected_policy["observation_shape"])),
            "masks_exact": False,
        }
    actual_array = np.asarray(actual_policy.get("observation"))
    expected_array = np.asarray(expected_policy["observation"])
    same_shape = actual_array.shape == expected_array.shape
    differing = (
        int(np.count_nonzero(actual_array != expected_array))
        if same_shape
        else None
    )
    return {
        "available": True,
        "shape": list(actual_array.shape),
        "expected_shape": list(expected_array.shape),
        "exact": bool(same_shape and differing == 0),
        "differing_values": differing,
        "total_values": int(expected_array.size),
        "masks_exact": actual_policy.get("masks") == expected_policy.get("masks"),
    }


def _snapshot_from_tracker(adapter: DirectTrackerShadowAdapter) -> dict[str, Any]:
    return adapter.comparison_snapshot()


def _load_direct_observations(
    observations: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    result = {}
    applied_packets = 0
    applied_field_counts: dict[str, int] = {}
    withheld_counts: dict[str, int] = {}
    with observations.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            frame = row.get("frame")
            snapshot = row.get("tracker_shadow")
            if isinstance(frame, str) and isinstance(snapshot, dict):
                result[frame] = snapshot
            ingest = row.get("tracker_ingest")
            if not isinstance(ingest, dict):
                continue
            if ingest.get("shadow_tracker_applied") is True:
                applied_packets += 1
            for path in ingest.get("shadow_applied_fields") or []:
                suffix = str(path).rsplit(".", 1)[-1]
                applied_field_counts[suffix] = applied_field_counts.get(suffix, 0) + 1
            for issue in ingest.get("shadow_withheld_fields") or []:
                if isinstance(issue, dict):
                    code = str(issue.get("code") or "unknown")
                    withheld_counts[code] = withheld_counts.get(code, 0) + 1
    return result, {
        "applied_packets": applied_packets,
        "applied_field_counts": dict(sorted(applied_field_counts.items())),
        "withheld_counts": dict(sorted(withheld_counts.items())),
    }


def _default_ocr_reader(
    session: Path,
    spec: dict[str, Any],
) -> Callable[[dict[str, Any]], dict[str, Any] | None]:
    tool_cache = (session / "tool_cache" / "ultralytics").resolve()
    tool_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(tool_cache))
    import cv2
    from src.cv_bridge.perception import PerceptionModule

    perception = PerceptionModule()
    perception.set_own_team(spec.get("own_team") or [])
    perception.set_enemy_team(spec.get("enemy_team") or [])

    def read(case: dict[str, Any]) -> dict[str, Any] | None:
        frame = cv2.imread(str(session / case["frame"].replace("\\", "/")))
        if frame is None:
            return None
        return perception.extract_battle_data(frame)

    return read


def build_report(
    session: Path,
    observations: Path,
    review: Path,
    *,
    run_ocr: bool,
    ocr_reader: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    spec = json.loads(review.read_text(encoding="utf-8"))
    if spec.get("session") != session.name:
        raise ValueError("review specification does not match session")
    if spec.get("field_policy_version") != A2_FIELD_POLICY_VERSION:
        raise ValueError("review specification field policy does not match")

    direct_by_frame, application_coverage = _load_direct_observations(observations)
    truth_adapter = DirectTrackerShadowAdapter(clock_mode="replay")
    ocr_adapter = DirectTrackerShadowAdapter(clock_mode="replay")
    if run_ocr and ocr_reader is None:
        ocr_reader = _default_ocr_reader(session, spec)

    case_results = []
    for case in spec.get("tracker_cases", []):
        truth_adapter.shadow_tracker.update_from_perception(_truth_payload(case))
        truth = _snapshot_from_tracker(truth_adapter)
        direct = direct_by_frame.get(case["frame"])
        direct_checks = _state_checks(direct, case)

        ocr_snapshot = None
        if run_ocr and ocr_reader is not None:
            ocr = ocr_reader(case)
            if isinstance(ocr, dict):
                ocr_adapter.shadow_tracker.update_from_perception({
                    "state": case["state"],
                    "battle_format": "doubles",
                    "ocr": ocr,
                })
                ocr_snapshot = _snapshot_from_tracker(ocr_adapter)
        ocr_checks = _state_checks(ocr_snapshot, case) if run_ocr else []

        case_results.append({
            "id": case["id"],
            "frame": case["frame"],
            "direct": {
                "available": direct is not None,
                "state_checks": direct_checks,
                "state_all_passed": bool(direct_checks) and all(
                    check["passed"] for check in direct_checks
                ),
                "policy_tensor": _tensor_comparison(direct, truth),
            },
            "legacy_ocr": {
                "status": "completed" if run_ocr else "not_run",
                "available": ocr_snapshot is not None,
                "state_checks": ocr_checks,
                "state_all_passed": bool(ocr_checks) and all(
                    check["passed"] for check in ocr_checks
                ),
                "policy_tensor": (
                    _tensor_comparison(ocr_snapshot, truth)
                    if run_ocr
                    else None
                ),
            },
        })

    direct_checks = [
        check
        for case in case_results
        for check in case["direct"]["state_checks"]
    ]
    ocr_checks = [
        check
        for case in case_results
        for check in case["legacy_ocr"]["state_checks"]
    ]
    direct_tensors_exact = sum(
        case["direct"]["policy_tensor"]["exact"]
        for case in case_results
    )
    return {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "session": session.name,
        "observations": str(observations),
        "review": str(review),
        "field_policy": {
            "version": A2_FIELD_POLICY_VERSION,
            "approved": [
                "player_active.species_id",
                "player_active.hp",
                "player_active.max_hp",
            ],
            "confidence": "validated typed evidence; no probabilistic fallback",
            "unavailable": "withhold the complete private shadow update",
            "contradictory": "withhold the complete private shadow update",
            "freshness": "field expiry inherited from the typed UI evidence TTL",
            "reset": "clear the private tracker on identity epoch or integrity boundary",
        },
        "application_coverage": application_coverage,
        "cases": case_results,
        "direct_summary": {
            "cases": len(case_results),
            "state_checks": len(direct_checks),
            "state_passed": sum(check["passed"] for check in direct_checks),
            "state_failed": sum(not check["passed"] for check in direct_checks),
            "policy_tensors_exact": direct_tensors_exact,
            "policy_tensors_failed": len(case_results) - direct_tensors_exact,
            "all_passed": bool(case_results) and all(
                case["direct"]["state_all_passed"]
                and case["direct"]["policy_tensor"]["exact"]
                and case["direct"]["policy_tensor"]["masks_exact"]
                for case in case_results
            ),
        },
        "legacy_ocr_summary": {
            "status": "completed" if run_ocr else "not_run",
            "state_checks": len(ocr_checks),
            "state_passed": sum(check["passed"] for check in ocr_checks),
            "state_failed": sum(not check["passed"] for check in ocr_checks),
            "note": "OCR disagreements are diagnostics and are never blended into direct state.",
        },
        "tracker_apply_authorized": False,
        "state_authority": False,
        "command_ready": False,
        "production_ready": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-ocr", action="store_true")
    args = parser.parse_args()
    report = build_report(
        args.session,
        args.observations,
        args.review,
        run_ocr=args.run_ocr,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({
        "direct": report["direct_summary"],
        "legacy_ocr": report["legacy_ocr_summary"],
        "production_ready": False,
    }))


if __name__ == "__main__":
    main()
