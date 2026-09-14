#!/usr/bin/env python3
"""Run matched frozen/partial/joint counterfactual-Q representation arms.

All arms consume the same packet-refreshed train artifact and the same
recensored validation artifact.  This is an offline ranking experiment only:
it does not alter the untouched V3a policy or connect Q to reranking/live play.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# The driver is commonly invoked as ``python scripts/...``.  In that mode
# Python places ``scripts/`` (rather than the repository root) on sys.path,
# so make the root explicit before importing sibling script helpers below.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], *, log_path: Path) -> None:
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        (result.stdout or "") + ("\n[stderr]\n" + result.stderr if result.stderr else ""),
        encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}); see {log_path}\n"
            f"{(result.stdout or '')[-2000:]}\n{(result.stderr or '')[-2000:]}"
        )


def _collection_gate(report_path: Path | None) -> dict[str, Any] | None:
    if report_path is None:
        return None
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    if "rows_written" in payload:
        return payload
    merged = payload.get("merge") or {}
    censoring = payload.get("censoring_after") or {}
    rows = int(merged.get("merged_rows", 0))
    censored = int(sum(int(value.get("censored", 0)) for value in censoring.values() if isinstance(value, dict)))
    return {
        **payload,
        "rows_written": rows,
        "censored_rows": censored,
        "censoring_source": "recensor_report.censoring_after",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train-forks", type=Path, required=True)
    parser.add_argument("--validation-forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-pin", type=Path, required=True)
    parser.add_argument("--validation-collection-report", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--modes", default="frozen,partial,joint")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-updates", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--ranking-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--censor-threshold", type=float, default=0.05)
    parser.add_argument("--orientation-gap-threshold", type=float, default=0.10)
    args = parser.parse_args()
    modes = tuple(dict.fromkeys(item.strip().casefold() for item in args.modes.split(",") if item.strip()))
    seeds = tuple(int(item.strip()) for item in args.seeds.split(",") if item.strip())
    if not modes or any(mode not in {"frozen", "partial", "joint"} for mode in modes):
        raise SystemExit("--modes must be a comma-separated subset of frozen,partial,joint")
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")
    for name in ("model", "train_forks", "validation_forks", "typed_vocab", "policy_registry", "simulator_pin"):
        path = Path(getattr(args, name)).resolve()
        if not path.is_file():
            raise SystemExit(f"required artifact not found: {path}")
        setattr(args, name, path)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.validation_collection_report is None:
        # Fresh all-row recollection publishes ``recollection_report.json``;
        # older recensor runs used the other two names.  Bind whichever
        # immutable report sits beside the validation artifact so the censor
        # gate cannot silently become ``null``.
        for name in (
            "recollection_report.json",
            "recensor_report.json",
            "collection_report.json",
        ):
            candidate = args.validation_forks.parent / name
            if candidate.is_file():
                args.validation_collection_report = candidate
                break
    elif not args.validation_collection_report.is_file():
        raise SystemExit(f"validation collection report not found: {args.validation_collection_report}")
    if args.validation_collection_report is not None:
        args.validation_collection_report = args.validation_collection_report.resolve()

    arms: list[dict[str, Any]] = []
    for mode in modes:
        for seed in seeds:
            arm_dir = args.out_dir / mode / f"seed_{seed}"
            arm_dir.mkdir(parents=True, exist_ok=True)
            heads = arm_dir / "q_heads.pt"
            train_report = arm_dir / "q_train_report.json"
            train_command = [
                sys.executable,
                str(ROOT / "scripts" / "train_counterfactual_q.py"),
                "--model", str(args.model),
                "--forks", str(args.train_forks),
                "--typed-vocab", str(args.typed_vocab),
                "--policy-registry", str(args.policy_registry),
                "--simulator-pin", str(args.simulator_pin),
                "--heads-out", str(heads),
                "--out", str(train_report),
                "--epochs", str(args.epochs),
                "--max-updates", str(args.max_updates),
                "--lr", str(args.lr),
                "--ranking-weight", str(args.ranking_weight),
                "--ranking-margin", str(args.ranking_margin),
                "--encoder-mode", mode,
                "--seed", str(seed),
                "--device", str(args.device),
            ]
            _run(train_command, log_path=arm_dir / "train.log")
            ranking_report = arm_dir / "q_ranking_report.json"
            eval_command = [
                sys.executable,
                str(ROOT / "scripts" / "evaluate_counterfactual_ranking.py"),
                "--model", str(args.model),
                "--policy-model", str(args.model),
                "--heads", str(heads),
                "--forks", str(args.validation_forks),
                "--typed-vocab", str(args.typed_vocab),
                "--simulator-pin", str(args.simulator_pin),
                "--bootstrap", str(args.bootstrap),
                "--seed", str(seed),
                "--device", str(args.device),
                "--out", str(ranking_report),
            ]
            _run(eval_command, log_path=arm_dir / "evaluate.log")
            train_payload = json.loads(train_report.read_text(encoding="utf-8"))
            ranking_payload = json.loads(ranking_report.read_text(encoding="utf-8"))
            arms.append({
                "mode": mode,
                "seed": seed,
                "heads": str(heads),
                "train_report": str(train_report),
                "ranking_report": str(ranking_report),
                "trainable_model_parameter_count": train_payload.get("trainable_model_parameter_count"),
                "trainable_model_parameter_names": train_payload.get("trainable_model_parameter_names", []),
                "semantic_action_embeddings_trainable": train_payload.get("semantic_action_embeddings_trainable", True),
                "metrics": ranking_payload.get("metrics", {}),
                "q_model_state_loaded": ranking_payload.get("q_model_state_loaded", False),
            })

    # Reuse the established promotion-facing gate per architecture arm.  It is
    # intentionally descriptive: the 12-family screen is not a promotion
    # decision, and a failing gate must not trigger reranking/live play.
    from scripts.run_counterfactual_q_confirmation import _confirmation_gate  # noqa: E402

    collection = _collection_gate(args.validation_collection_report)
    mode_reports = []
    for mode in modes:
        seed_reports = [arm for arm in arms if arm["mode"] == mode]
        gate = _confirmation_gate(
            seed_reports,
            collection,
            censor_threshold=args.censor_threshold,
            orientation_gap_threshold=args.orientation_gap_threshold,
        )
        mode_reports.append({"mode": mode, "seed_reports": seed_reports, "gate": gate})
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model),
        "train_forks": str(args.train_forks),
        "validation_forks": str(args.validation_forks),
        "train_forks_sha256": _sha256(args.train_forks),
        "validation_forks_sha256": _sha256(args.validation_forks),
        "typed_vocab": str(args.typed_vocab),
        "policy_registry": str(args.policy_registry),
        "simulator_pin": str(args.simulator_pin),
        "modes": list(modes),
        "seeds": list(seeds),
        "objective": {
            "authoritative_label": "terminal_win_rate",
            "representation_arms": {
                "frozen": "Q heads plus semantic action embeddings; encoder frozen",
                "partial": "Q heads plus semantic action embeddings and final Transformer encoder block",
                "joint": "Q heads plus semantic action embeddings and full encoder",
            },
            "selection_screen": "12-family validation artifact; not a promotion gate",
        },
        "validation_collection_report": str(args.validation_collection_report) if args.validation_collection_report else None,
        "arms": arms,
        "mode_reports": mode_reports,
        "status": "completed",
        "promotion": "disconnected_from_reranking_and_live_play",
    }
    out = args.out_dir / "representation_ablation_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
