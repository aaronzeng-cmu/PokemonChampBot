#!/usr/bin/env python3
"""Finalize the repository-wide decision after consuming the sealed holdout.

The sealed benchmark is a one-shot resource.  This command binds the completed
collection/evaluation hashes to the candidate lock, records the failed (or
non-promoted) decision, and leaves an immutable receipt beside the lock.  It is
safe to rerun only when the exact same receipt already exists; it never creates
an alternate output-directory loophole.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolved(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise SystemExit(f"expected JSON object in {path}")
    return dict(payload)


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _write_immutable(path: Path, payload: Mapping[str, Any]) -> str:
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if path.exists():
        actual = _sha256(path)
        expected = hashlib.sha256(encoded).hexdigest()
        if actual != expected:
            raise SystemExit(f"immutable decision artifact already exists with different content: {path}")
        return actual
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock",
        type=Path,
        default=Path("models/experiments/deployable_marginal_selector_v1/candidate_lock.json"),
    )
    parser.add_argument(
        "--holdout-dir",
        type=Path,
        default=Path("models/experiments/sealed_holdout_v1"),
    )
    parser.add_argument("--reason", default="sealed holdout family-bootstrap gate was inconclusive; candidate not promoted")
    args = parser.parse_args()
    lock_path = _resolved(args.lock)
    holdout_dir = _resolved(args.holdout_dir)
    if not lock_path.is_file():
        raise SystemExit(f"candidate lock not found: {lock_path}")
    lock = _read_json(lock_path)
    status = str(lock.get("status") or "")
    if status not in {"locked_for_sealed_holdout", "holdout_failed"}:
        raise SystemExit(f"unexpected candidate-lock status: {status!r}")
    if status == "holdout_failed":
        # Finalization is intentionally idempotent.  A second invocation must
        # report the existing immutable receipt rather than rewriting the lock
        # timestamp and then failing with a confusing hash mismatch.
        receipt_value = lock.get("holdout_consumption_receipt")
        decision_value = lock.get("decision_record")
        if (
            isinstance(receipt_value, str)
            and isinstance(decision_value, str)
            and _resolved(receipt_value).is_file()
            and _resolved(decision_value).is_file()
        ):
            print(
                json.dumps(
                    {
                        "status": "already_finalized",
                        "lock": str(lock_path),
                        "receipt": str(_resolved(receipt_value)),
                        "decision": str(_resolved(decision_value)),
                    },
                    indent=2,
                )
            )
            return 0

    collection = holdout_dir / "collection" / "collection_report.json"
    dense_manifest = holdout_dir / "dense_v2" / "manifest.json"
    evaluation = holdout_dir / "holdout_evaluation.json"
    for path in (collection, dense_manifest, evaluation):
        if not path.is_file():
            raise SystemExit(f"sealed holdout artifact is missing: {path}")
    collection_payload = _read_json(collection)
    evaluation_payload = _read_json(evaluation)
    if collection_payload.get("split") != "holdout" or not collection_payload.get("holdout_consumed"):
        raise SystemExit("collection report does not prove explicit sealed holdout consumption")
    if evaluation_payload.get("split") != "holdout":
        raise SystemExit("evaluation artifact is not a holdout evaluation")

    lock_before_sha = _sha256(lock_path)
    now = datetime.now(timezone.utc).isoformat()
    receipt_path = lock_path.parent / "holdout_consumption_receipt.json"
    decision_path = lock_path.parent / "holdout_decision.json"

    # The candidate surface is deliberately explicit.  The offline holdout
    # used a V3a-led bounded surface; live shadowing is stricter because native
    # simulator state is unavailable in CV.
    lock["schema_version"] = max(2, int(lock.get("schema_version", 1)))
    lock["status"] = "holdout_failed"
    lock["decision_record"] = _relative(decision_path)
    lock["holdout_consumption_receipt"] = _relative(receipt_path)
    lock["candidate_generator"] = {
        "schema_version": 1,
        "holdout": {
            "surface_id": "recovered_v3a_top_k_plus_damaging_exploratory_candidate_plus_simulator_native_max_damage",
            "ordinary_top_k": 6,
            "max_actions": 8,
            "forced_switch": "all_legal_joint_candidates_plus_simulator_native_max_damage_if_missing",
            "v3a_top1_assertion": "collector/evaluator must compare explicit BC inference against source masks; collection order is not evidence",
            "opponent_actions": "fixed_registry_continuation_mixture",
        },
        "live_shadow": {
            "surface_id": "recovered_v3a_top_k_only",
            "ordinary_top_k": 6,
            "forced_switch": "baseline_only",
            "voluntary_switch": "baseline_only",
            "native_max_damage": "unavailable_without_simulator_state; never synthesized",
        },
    }
    selector_binding = dict(lock.get("deployable_selector") or {})
    selector_binding["candidate_surface"] = (
        "recovered_v3a_top_k_only; ordinary move requests only; "
        "forced and voluntary switches remain baseline-only in live shadow"
    )
    lock["deployable_selector"] = selector_binding
    lock["research_reference"] = {
        **dict(lock.get("research_reference") or {}),
        "note": "Three dense checkpoints are research lineage; deployed selector is one independently trained marginal-model seed.",
    }
    lock["holdout_policy"] = {
        **dict(lock.get("holdout_policy") or {}),
        "sealed": True,
        "training_access": False,
        "selection_access": False,
        "consumed_at": now,
        "consumption_receipt": _relative(receipt_path),
    }
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    lock_after_sha = _sha256(lock_path)

    receipt = {
        "schema_version": 1,
        "artifact_kind": "sealed_holdout_consumption_receipt",
        "status": "consumed_not_promoted",
        "consumed_at": now,
        "candidate_lock": _relative(lock_path),
        "candidate_lock_sha256_before": lock_before_sha,
        "candidate_lock_sha256_after": lock_after_sha,
        "collection_report": _relative(collection),
        "collection_report_sha256": _sha256(collection),
        "dense_manifest": _relative(dense_manifest),
        "dense_manifest_sha256": _sha256(dense_manifest),
        "evaluation": _relative(evaluation),
        "evaluation_sha256": _sha256(evaluation),
        "split": "holdout",
        "holdout_consumed": True,
        "training_access": False,
        "selection_access": False,
        "decision": "not_promoted",
        "reason": str(args.reason),
    }
    receipt_sha = _write_immutable(receipt_path, receipt)
    decision = {
        "schema_version": 1,
        "artifact_kind": "sealed_holdout_decision",
        "status": "holdout_failed",
        "decided_at": now,
        "candidate_lock": _relative(lock_path),
        "candidate_lock_sha256": lock_after_sha,
        "holdout_consumption_receipt": _relative(receipt_path),
        "holdout_consumption_receipt_sha256": receipt_sha,
        "evaluation": _relative(evaluation),
        "evaluation_sha256": _sha256(evaluation),
        "metrics": {
            "state_weighted_regret_delta": evaluation_payload.get("paired_selector_minus_v3a", {}).get("state_weighted_delta"),
            "family_macro_regret_delta": evaluation_payload.get("paired_selector_minus_v3a", {}).get("family_bootstrap", {}).get("point"),
            "family_bootstrap_ci95": evaluation_payload.get("paired_selector_minus_v3a", {}).get("family_bootstrap", {}).get("ci95"),
            "forced_switch_delta": evaluation_payload.get("slices", {}).get("forced_switch", {}).get("delta"),
        },
        "promotion": "closed",
        "reason": str(args.reason),
        "no_live_taps": True,
        "no_training_from_holdout": True,
    }
    decision_sha = _write_immutable(decision_path, decision)
    print(json.dumps({
        "status": "holdout_failed",
        "lock": str(lock_path),
        "lock_sha256": lock_after_sha,
        "receipt": str(receipt_path),
        "receipt_sha256": receipt_sha,
        "decision": str(decision_path),
        "decision_sha256": decision_sha,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
