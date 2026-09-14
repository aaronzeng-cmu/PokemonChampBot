#!/usr/bin/env python3
"""Collect and evaluate the locked deployable selector on the sealed holdout.

This is intentionally separate from the general-team training collector.  It
requires the candidate lock, verifies every bound file hash, requires a
family-complete matched-orientation schedule, and refuses to overwrite a
completed holdout result.  No optimizer or model-selection step is run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.rl.team_scheduler import materialize_team_schedule  # noqa: E402
from src.doubles.teams.team_corpus import load_team_corpus  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _locked_path(value: str, *, root: Path = ROOT) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _verify_lock(lock_path: Path) -> dict[str, Any]:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(lock, Mapping):
        raise SystemExit("candidate lock is missing or malformed")
    # A consumed holdout is a repository-wide decision, not an output-directory
    # convention.  Once the lock has been finalized, refuse collection even if
    # an operator points this script at a fresh directory.
    status = str(lock.get("status") or "")
    if status != "locked_for_sealed_holdout":
        if status == "holdout_failed":
            decision = lock.get("decision_record") or lock.get("holdout_decision")
            raise SystemExit(
                "sealed holdout has already been consumed and failed promotion; "
                f"decision record: {decision or '<missing>'}"
            )
        raise SystemExit("candidate lock is missing or not locked_for_sealed_holdout")
    receipt_value = lock.get("holdout_consumption_receipt")
    if isinstance(receipt_value, str) and receipt_value.strip():
        receipt_path = _locked_path(receipt_value)
        if receipt_path.is_file():
            raise SystemExit(
                "sealed holdout consumption receipt already exists; refusing a second run: "
                f"{receipt_path}"
            )
    holdout_policy = lock.get("holdout_policy") or {}
    if holdout_policy.get("training_access") or holdout_policy.get("selection_access"):
        raise SystemExit("candidate lock permits holdout training or checkpoint selection")
    checks: list[tuple[str, str, str]] = []
    reference = lock.get("research_reference") or {}
    checks.extend(
        [
            ("training_manifest", str(reference.get("training_artifact")), str(reference.get("training_manifest_sha256"))),
            ("validation_manifest", str(reference.get("validation_artifact")), str(reference.get("validation_manifest_sha256"))),
        ]
    )
    selector = lock.get("deployable_selector") or {}
    checks.append(("deployable_selector", str(selector.get("path")), str(selector.get("sha256"))))
    generator = lock.get("candidate_generator") or {}
    holdout_surface = generator.get("holdout") if isinstance(generator, Mapping) else None
    live_surface = generator.get("live_shadow") if isinstance(generator, Mapping) else None
    if not isinstance(holdout_surface, Mapping) or str(
        holdout_surface.get("surface_id") or ""
    ) != "recovered_v3a_top_k_plus_damaging_exploratory_candidate_plus_simulator_native_max_damage":
        raise SystemExit("candidate lock does not bind the exact sealed-holdout candidate surface")
    if not isinstance(live_surface, Mapping) or str(
        live_surface.get("surface_id") or ""
    ) != "recovered_v3a_top_k_only":
        raise SystemExit("candidate lock does not bind the exact live-shadow candidate surface")
    ensemble = lock.get("frozen_ensemble") or {}
    checkpoints = ensemble.get("checkpoints") or []
    if str(ensemble.get("weighting") or "") != "equal" or not checkpoints:
        raise SystemExit("candidate lock is missing an equal-weight frozen ensemble")
    for index, checkpoint in enumerate(checkpoints):
        if not isinstance(checkpoint, Mapping):
            raise SystemExit(f"candidate lock has invalid frozen checkpoint entry {index}")
        checks.append(
            (
                f"frozen_ensemble_checkpoint_{index}",
                str(checkpoint.get("path")),
                str(checkpoint.get("sha256")),
            )
        )
    baseline = lock.get("v3a_baseline") or {}
    checks.append(("v3a_baseline", str(baseline.get("path")), str(baseline.get("sha256"))))
    contracts = lock.get("contracts") or {}
    checks.extend(
        [
            ("typed_vocab", str(contracts.get("typed_vocab")), str(contracts.get("typed_vocab_sha256"))),
            ("policy_registry", str(contracts.get("policy_registry")), str(contracts.get("policy_registry_sha256"))),
        ]
    )
    simulator = lock.get("simulator") or {}
    checks.append(("simulator_pin", str(simulator.get("pin")), str(simulator.get("pin_sha256"))))
    for name, raw_path, expected in checks:
        path = _locked_path(raw_path)
        if not path.is_file():
            raise SystemExit(f"candidate lock file missing for {name}: {path}")
        actual = _sha256(path)
        if not expected or actual != expected.lower():
            raise SystemExit(f"candidate lock hash mismatch for {name}: expected {expected}, got {actual}")
    expected_commit = str(simulator.get("commit") or "")
    expected_dist = str(simulator.get("dist_sha256") or "")
    if not expected_commit or not expected_dist:
        raise SystemExit("candidate lock is missing simulator commit/dist hash")
    return dict(lock)


def _run(command: list[str], *, label: str, cwd: Path) -> None:
    print(f"[sealed-holdout] {label}: {' '.join(command)}", flush=True)
    result = subprocess.run(command, cwd=str(cwd), check=False)
    if result.returncode:
        raise SystemExit(f"{label} failed with exit code {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock",
        type=Path,
        default=Path("models/experiments/deployable_marginal_selector_v1/candidate_lock.json"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--battles", type=int, default=84)
    parser.add_argument("--states-per-battle", type=int, default=8)
    parser.add_argument("--actions", type=int, default=6)
    parser.add_argument("--future-seeds", type=int, default=4)
    parser.add_argument("--adaptive-future-seeds", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--censored-horizon", type=int, default=48)
    parser.add_argument("--max-state-requests", type=int, default=128)
    parser.add_argument("--phase-quotas", default="late=1")
    parser.add_argument("--strata-quotas", default="endgame=1")
    parser.add_argument("--family-pool-size", type=int, default=42)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--battle-id-prefix", default="sealed_holdout_v1")
    parser.add_argument("--wall-clock-cap", type=float, default=30.0)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.battles <= 0 or args.battles % 2:
        raise SystemExit("--battles must be a positive even number for matched orientations")
    if args.family_pool_size <= 0:
        raise SystemExit("--family-pool-size must be positive")
    args.lock = args.lock.resolve()
    args.out_dir = args.out_dir.resolve()
    if not args.lock.is_file():
        raise SystemExit(f"candidate lock not found: {args.lock}")
    lock = _verify_lock(args.lock)
    completed = args.out_dir / "holdout_evaluation.json"
    if completed.is_file():
        # ``--resume`` is only for recovering an interrupted collection or
        # conversion.  Once the evaluation artifact exists, rerunning it
        # would consume the sealed benchmark a second time.
        raise SystemExit("sealed holdout evaluation already exists; refusing a second run")
    corpus_manifest = ROOT / "teams" / "reg_mb_general_v2" / "manifest.json"
    corpus = load_team_corpus(corpus_manifest, require_nonempty=True, require_showdown_verified=True)
    schedule = materialize_team_schedule(
        corpus,
        split="holdout",
        battles=args.battles,
        seed=args.seed,
        avoid_same_family=True,
        family_pool_size=args.family_pool_size,
        matched_orientations=True,
    )
    family_counts = schedule.get("learner_family_orientation_counts") or {}
    required_families = set(schedule.get("family_pool_ids") or ())
    scheduled_families = set(family_counts)
    missing = sorted(required_families - scheduled_families)
    unpaired = sorted(
        family
        for family in required_families
        if not (family_counts.get(family, {}).get("candidate_challenges") and family_counts.get(family, {}).get("opponent_challenges"))
    )
    if missing or unpaired:
        raise SystemExit(
            "sealed schedule is not family-complete: "
            f"missing={missing[:5]}, unpaired={unpaired[:5]}"
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "sealed_schedule_preview.json").write_text(
        json.dumps(schedule, indent=2), encoding="utf-8"
    )
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run",
            "out_dir": str(args.out_dir),
            "families": len(required_families),
            "battles": args.battles,
            "orientation_counts": schedule.get("orientation_counts"),
            "schedule_sha256": schedule.get("sha256"),
        }, indent=2))
        return

    collection_dir = args.out_dir / "collection"
    general_command = [
        sys.executable,
        str(ROOT / "scripts" / "run_counterfactual_general_team.py"),
        "--corpus-manifest",
        str(corpus_manifest),
        "--policy-registry",
        str(ROOT / "config" / "counterfactual" / "policy_registry_v2.json"),
        "--typed-vocab",
        str(ROOT / "config" / "datasets" / "reg_mb_typed_vocab_v2.json"),
        "--simulator-root",
        str((ROOT / ".." / "pokemon-showdown").resolve()),
        "--pin",
        str(ROOT / "config" / "simulator" / "pokemon_showdown.json"),
        "--split",
        "holdout",
        "--consume-sealed-holdout",
        "--battles",
        str(args.battles),
        "--states-per-battle",
        str(args.states_per_battle),
        "--actions",
        str(args.actions),
        "--future-seeds",
        str(args.future_seeds),
        "--adaptive-future-seeds",
        str(args.adaptive_future_seeds),
        "--horizon",
        str(args.horizon),
        "--censored-horizon",
        str(args.censored_horizon),
        "--max-state-requests",
        str(args.max_state_requests),
        "--phase-quotas",
        str(args.phase_quotas),
        "--strata-quotas",
        str(args.strata_quotas),
        "--family-pool-size",
        str(args.family_pool_size),
        "--matched-orientations",
        "--require-family-both-orientations",
        "--wall-clock-cap",
        str(args.wall_clock_cap),
        "--seed",
        str(args.seed),
        "--battle-id-prefix",
        str(args.battle_id_prefix),
        "--policy-device",
        str(args.policy_device),
        "--out-dir",
        str(collection_dir),
        "--execute",
    ]
    if args.resume:
        general_command.append("--resume")
    _run(general_command, label="general holdout collection", cwd=ROOT)
    collection_report = collection_dir / "collection_report.json"
    if not collection_report.is_file():
        raise SystemExit("general holdout collector completed without collection_report.json")
    report = json.loads(collection_report.read_text(encoding="utf-8"))
    if report.get("split") != "holdout" or not report.get("holdout_consumed"):
        raise SystemExit("holdout collector report does not prove explicit holdout consumption")

    # The dense converter's ``source-count`` is a selection limit, not a
    # schedule size.  A sealed holdout must include every collected source;
    # passing a small pilot value here would silently turn the full holdout
    # into a one-source artifact.  Derive the exact count from the collector's
    # persisted source artifact so resumed runs cannot change the selection.
    source_artifact = collection_dir / "sources.jsonl"
    if not source_artifact.is_file():
        raise SystemExit("holdout collector completed without sources.jsonl")
    with source_artifact.open("r", encoding="utf-8") as handle:
        source_count = sum(1 for _ in handle)
    if source_count <= 0:
        raise SystemExit("sealed holdout collector produced no source states")

    dense_dir = args.out_dir / "dense_v2"
    converter_command = [
        sys.executable,
        str(ROOT / "scripts" / "collect_dense_decision_transitions.py"),
        "--forks",
        str(collection_dir / "forks.jsonl"),
        "--typed-vocab",
        str(ROOT / "config" / "datasets" / "reg_mb_typed_vocab_v2.json"),
        "--policy-registry",
        str(ROOT / "config" / "counterfactual" / "policy_registry_v2.json"),
        "--simulator-root",
        str((ROOT / ".." / "pokemon-showdown").resolve()),
        "--pin",
        str(ROOT / "config" / "simulator" / "pokemon_showdown.json"),
        "--source-count",
        str(source_count),
        "--expected-split",
        "holdout",
        "--min-families",
        str(args.family_pool_size),
        "--require-matched-orientations",
        "--max-actions",
        "8",
        "--future-seeds",
        str(args.future_seeds),
        "--policy-device",
        str(args.policy_device),
        "--wall-clock-cap",
        str(args.wall_clock_cap),
        "--out-dir",
        str(dense_dir),
    ]
    _run(converter_command, label="dense holdout conversion", cwd=ROOT)
    dense_manifest = dense_dir / "manifest.json"
    if not dense_manifest.is_file():
        raise SystemExit("dense holdout conversion completed without manifest.json")

    selector_path = _locked_path(str((lock.get("deployable_selector") or {}).get("path")))
    evaluation_command = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate_marginal_reranker.py"),
        "--artifact",
        str(dense_dir),
        "--checkpoint",
        str(selector_path),
        "--out",
        str(completed),
        "--split",
        "holdout",
        "--policies",
        "bc_v3a_typed_recovered,opponent:max-damage-v1",
        "--policy-weights",
        "0.5,0.5",
        "--batch-size",
        "512",
        "--device",
        str(args.device),
        "--collection-report",
        str(collection_report),
        "--v3a-checkpoint",
        str(_locked_path(str((lock.get("v3a_baseline") or {}).get("path")))),
        "--typed-vocab",
        str(_locked_path(str((lock.get("contracts") or {}).get("typed_vocab")))),
        "--assert-v3a-top1",
        "--bootstrap-replicates",
        str(args.bootstrap_replicates),
        "--seed",
        str(args.seed),
    ]
    _run(evaluation_command, label="deployable selector holdout evaluation", cwd=ROOT)
    print(json.dumps({
        "status": "completed",
        "lock": str(args.lock),
        "collection_report": str(collection_report),
        "dense_manifest": str(dense_manifest),
        "evaluation": str(completed),
    }, indent=2))


if __name__ == "__main__":
    main()
