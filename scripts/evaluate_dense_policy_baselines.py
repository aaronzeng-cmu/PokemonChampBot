"""Evaluate deployable policy baselines on a dense transition artifact.

The dense trainer's historical ``max_damage`` metric is an *empirical* oracle:
it chooses the candidate with the largest realized damage after the turn.  This
script adds the actual simulator-native MaxDamage selector.  It restores each
source snapshot, asks the pinned Showdown bridge for its pre-turn choice, and
scores that canonical choice only when it is present on the collected legal
candidate surface.  Unavailable choices are reported as missing coverage
rather than silently replaced by the empirical oracle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_dense_dynamics import _empirical_utility, _family_id, _is_forced_switch, _phase_label  # noqa: E402
from src.doubles.rl.dense_transition import candidate_from_showdown_choice, load_dense_artifact  # noqa: E402
from src.doubles.rl.state_fork_collector import ShowdownBattleBridge, SimulatorPin, legality_mask_hash  # noqa: E402
from src.doubles.rl.counterfactual_strata import endgame_flags  # noqa: E402


def _summary(details: list[dict[str, Any]]) -> dict[str, Any]:
    family: dict[str, list[float]] = defaultdict(list)
    for row in details:
        family[str(row.get("family_id") or "unknown")].append(float(row["regret"]))
    return {
        "groups": len(details),
        "regret": float(np.mean([row["regret"] for row in details])) if details else None,
        "hit_rate": float(np.mean([row["hit"] for row in details])) if details else None,
        "family_macro_regret": float(np.mean([np.mean(values) for values in family.values()])) if family else None,
        "families": len(family),
        "orientation": {
            side: {
                "groups": sum(row.get("orientation") == side for row in details),
                "regret": float(np.mean([row["regret"] for row in details if row.get("orientation") == side]))
                if any(row.get("orientation") == side for row in details) else None,
            }
            for side in ("p1", "p2")
        },
        "phase": {
            phase: {
                "groups": sum(row.get("phase") == phase for row in details),
                "regret": float(np.mean([row["regret"] for row in details if row.get("phase") == phase]))
                if any(row.get("phase") == phase for row in details) else None,
            }
            for phase in ("early", "middle", "late")
        },
        "forced_switch_groups": sum(bool(row.get("forced_switch")) for row in details),
        "one_side_endgame_groups": sum(
            bool(row.get("one_side_endgame", row.get("endgame"))) for row in details
        ),
        "mutual_endgame_groups": sum(
            bool(row.get("mutual_endgame", row.get("endgame"))) for row in details
        ),
        # Deprecated historical field; it now denotes the strict mutual slice.
        "endgame_groups": sum(
            bool(row.get("mutual_endgame", row.get("endgame"))) for row in details
        ),
    }


def evaluate_native_max_damage(
    artifact: Path,
    *,
    simulator_root: Path,
    pin_path: Path,
    bootstrap_seed: int = 0,
    bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    manifest, sources, transitions = load_dense_artifact(artifact)
    pin = SimulatorPin.from_file(pin_path.resolve())
    if manifest.get("simulator_commit") and str(manifest["simulator_commit"]) != pin.commit:
        raise ValueError("dense artifact simulator commit does not match the requested pin")
    grouped: dict[tuple[str, str, str], list[Any]] = defaultdict(list)
    for transition in transitions:
        grouped[
            (
                transition.source_state_hash,
                transition.opponent_policy_id,
                json.dumps(transition.future_seed, sort_keys=True, separators=(",", ":")),
            )
        ].append(transition)
    details: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    native_cache: dict[str, tuple[int, int, str] | None] = {}
    with ShowdownBattleBridge(simulator_root=simulator_root.resolve()) as bridge:
        for (source_hash, opponent_policy, seed_key), values in sorted(grouped.items()):
            source = sources[source_hash]
            native_pair = native_cache.get(source_hash)
            if source_hash not in native_cache:
                try:
                    bridge.restore(source.snapshot)
                    request = bridge.request()
                    result = bridge.max_damage_choice(source.agent_side)
                    choice = str(result.get("choice") or "").strip()
                    if not choice or str(result.get("contract") or "") != "showdown_max_damage_v1":
                        raise ValueError("native MaxDamage returned no validated choice")
                    mask_hash = (
                        legality_mask_hash(source.mask_slot0, source.mask_slot1)
                        if source.mask_slot0 is not None and source.mask_slot1 is not None
                        else None
                    )
                    candidate = candidate_from_showdown_choice(
                        request,
                        side=source.agent_side,
                        choice=choice,
                        legality_mask_hash_value=mask_hash,
                    )
                    # Candidate surfaces are keyed by canonical action pair;
                    # the exact choice string is retained in the selected
                    # row below for auditability.
                    native_pair = candidate.action_pair
                except Exception as exc:  # pragma: no cover - simulator failure is artifact-specific
                    native_pair = None
                    unavailable.append({
                        "source_state_hash": source_hash,
                        "error": repr(exc),
                    })
                native_cache[source_hash] = native_pair
            best = max(_empirical_utility(row) for row in values)
            selected = next(
                (row for row in values if native_pair is not None and row.agent_candidate.action_pair == native_pair),
                None,
            )
            if selected is None:
                unavailable.append({
                    "source_state_hash": source_hash,
                    "opponent_policy_id": opponent_policy,
                    "future_seed": json.loads(seed_key),
                    "native_action": list(native_pair) if native_pair is not None else None,
                    "candidate_surface": [list(row.agent_candidate.action_pair) for row in values],
                })
                continue
            selected_value = _empirical_utility(selected)
            one_side_endgame, mutual_endgame = endgame_flags(source.to_dict())
            group_key = "|".join(
                (
                    source_hash,
                    opponent_policy,
                    seed_key,
                )
            )
            details.append({
                "group_key": group_key,
                "source_state_hash": source_hash,
                "opponent_policy_id": opponent_policy,
                "future_seed": json.loads(seed_key),
                "orientation": source.agent_side,
                "family_id": _family_id(selected, sources),
                "phase": _phase_label(selected),
                "forced_switch": _is_forced_switch(selected),
                "one_side_endgame": one_side_endgame,
                "mutual_endgame": mutual_endgame,
                "endgame": mutual_endgame,
                "native_action": selected.agent_candidate.to_dict(),
                "selected_empirical_utility": float(selected_value),
                "best_empirical_utility": float(best),
                "regret": float(best - selected_value),
                "hit": bool(selected_value >= best - 1e-8),
            })

    grouped_families: dict[str, list[float]] = defaultdict(list)
    for row in details:
        grouped_families[str(row["family_id"])].append(float(row["regret"]))
    family_values = [float(np.mean(values)) for values in grouped_families.values()]
    rng = random.Random(int(bootstrap_seed))
    draws = [
        float(np.mean([family_values[rng.randrange(len(family_values))] for _ in family_values]))
        for _ in range(max(1, int(bootstrap_replicates))
        )
    ] if family_values else []
    return {
        "schema_version": 2,
        "artifact": str(artifact.resolve()),
        "artifact_manifest_sha256": hashlib.sha256((artifact.resolve() / "manifest.json").read_bytes()).hexdigest()
        if artifact.resolve().is_dir() else hashlib.sha256(artifact.resolve().read_bytes()).hexdigest(),
        "simulator_pin": str(pin_path.resolve()),
        "simulator_commit": pin.commit,
        "simulator_dist_sha256": pin.dist_sha256,
        "policy": "simulator_native_max_damage",
        "decoder_contract": "showdown_max_damage_v1",
        "candidate_surface": "collected legal surface; unavailable native choices are excluded and counted",
        "groups_total": len(grouped),
        "groups_scored": len(details),
        "groups_unavailable": len(unavailable),
        "coverage": float(len(details) / len(grouped)) if grouped else 0.0,
        "summary": _summary(details),
        "details": details,
        "details_schema": "per-source/opponent-policy/future-seed selected native action and empirical utility",
        "family_bootstrap_regret_ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
            "unit": "roster_family",
            "replicates": int(bootstrap_replicates),
        },
        "unavailable_examples": unavailable[:100],
        "promotion_note": "This is the deployable pre-turn selector; empirical_damage_oracle remains a diagnostic upper bound.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    report = evaluate_native_max_damage(
        args.artifact.resolve(),
        simulator_root=args.simulator_root.resolve(),
        pin_path=args.pin.resolve(),
        bootstrap_replicates=args.bootstrap_replicates,
    )
    args.out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.out.resolve().write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
