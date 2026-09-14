#!/usr/bin/env python3
"""Run deterministic and lockstep controls for side-swapped forks.

The long-horizon mirror comparison is intentionally not the primary symmetry
invariant: a single stochastic event can change a continuation policy's next
choice.  This harness therefore separates three controls:

* same-side replay of one state/action/seed (reproducibility);
* mirror execution with both sides' first choices fixed, then synchronized to
  the next actionable agent boundary; and
* paired outcome distributions over a larger common-random-number seed batch.

The report is diagnostic only.  It never trains Q or connects a policy to
reranking, PPO, or live play.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recensor_counterfactual_forks import _binding_checkpoint, _callbacks  # noqa: E402
from scripts.run_counterfactual_pilot import _view_and_source  # noqa: E402
from scripts.run_counterfactual_mirrored_validation_fresh import (  # noqa: E402
    _packet,
    _outcome_payload,
    mirror_source,
    select_sources,
)
from src.core.data.typed_vocab import vocab_fingerprint  # noqa: E402
from src.core.training.data_contract import build_feature_contract  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    ForkSample,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    assert_artifact_simulator_pin,
    load_jsonl,
)
from src.doubles.rl.symmetry import (  # noqa: E402
    mirror_snapshot,
    normalize_split_event_line,
    swap_side_identifier,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _pointer_escape(value: Any) -> str:
    return str(value).replace("~", "~0").replace("/", "~1")


def _compact_diff_value(value: Any) -> Any:
    """Keep pointer diffs useful without embedding another full snapshot."""

    if isinstance(value, Mapping):
        return {
            "type": "object",
            "size": len(value),
            "keys": [str(key) for key in list(value)[:12]],
        }
    if isinstance(value, (list, tuple)):
        return {
            "type": "array",
            "size": len(value),
            "head": [_compact_diff_value(item) for item in list(value)[:4]],
        }
    return value


_STATE_BOOKKEEPING_FIELDS = frozenset(
    {
        "log",
        "inputlog",
        "messagelog",
        "sentlogpos",
        "sentrequests",
        "queue",
        "eventdepth",
        "events",
        "event",
        "lastmoveline",
        "prng",
        "prngseed",
        "debugmode",
        "strictchoices",
        "supportcancel",
        "reportexacthp",
        "reportpercentages",
        "rated",
        "forcerandomchance",
    }
)


def _diff_category(domain: str, pointer: str) -> str:
    if domain == "request":
        return "request_bookkeeping_or_order"
    if domain == "model_packet":
        return "model_packet_observed_difference"
    fields = {part.casefold() for part in pointer.split("/") if part}
    if fields & _STATE_BOOKKEEPING_FIELDS:
        return "serialization_bookkeeping"
    return "battle_semantic"


def _json_pointer_diffs(
    left: Any,
    right: Any,
    *,
    domain: str,
    limit: int = 128,
) -> dict[str, Any]:
    """Return bounded JSON-pointer diffs plus category counts."""

    differences: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    total = 0

    def visit(a: Any, b: Any, pointer: str) -> None:
        nonlocal total
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            keys = sorted(set(a) | set(b), key=lambda value: str(value))
            for key in keys:
                child = f"{pointer}/{_pointer_escape(key)}"
                if key not in a or key not in b:
                    category = _diff_category(domain, child)
                    counts[category] += 1
                    total += 1
                    if len(differences) < limit:
                        differences.append(
                            {
                                "pointer": child or "/",
                                "category": category,
                                "left": _compact_diff_value(a.get(key)) if key in a else "<missing>",
                                "right": _compact_diff_value(b.get(key)) if key in b else "<missing>",
                            }
                        )
                else:
                    visit(a[key], b[key], child)
            return
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            common = min(len(a), len(b))
            for index in range(common):
                visit(a[index], b[index], f"{pointer}/{index}")
            if len(a) != len(b):
                child = f"{pointer}/-"
                category = _diff_category(domain, child)
                counts[category] += 1
                total += 1
                if len(differences) < limit:
                    differences.append(
                        {
                            "pointer": child,
                            "category": category,
                            "left": {"length": len(a)},
                            "right": {"length": len(b)},
                        }
                    )
            return
        if a != b:
            category = _diff_category(domain, pointer or "/")
            counts[category] += 1
            total += 1
            if len(differences) < limit:
                differences.append(
                    {
                        "pointer": pointer or "/",
                        "category": category,
                        "left": _compact_diff_value(a),
                        "right": _compact_diff_value(b),
                    }
                )

    visit(left, right, "")
    return {
        "total": total,
        "truncated": total > len(differences),
        "categories": dict(sorted(counts.items())),
        "pointers": differences,
    }


def _opposite_side(side: str) -> str:
    if side not in {"p1", "p2"}:
        raise ValueError(f"unknown side {side!r}")
    return "p2" if side == "p1" else "p1"


def _side_request(request: Mapping[str, Any], side: str) -> Mapping[str, Any] | None:
    return next(
        (item for item in request.get("sides") or [] if item and item.get("id") == side),
        None,
    )


def _request_boundary(request: Mapping[str, Any], side: str) -> dict[str, Any]:
    """Describe the agent-facing decision boundary for one simulator state.

    ``Side.requestState`` is empty for a Showdown ``wait`` request, so the
    request payload itself is authoritative for distinguishing wait from a
    move/switch/preview decision.  Only fields exposed to the model boundary
    are retained here; internal request ordering is handled by pointer diffs.
    """

    summary = request.get("summary") or {}
    side_payload = _side_request(request, side) or {}
    side_request = side_payload.get("request") or {}
    if bool(summary.get("ended")):
        request_type = "terminal"
        forced = []
    elif bool(side_request.get("wait")):
        request_type = "wait"
        forced = []
    elif side_request.get("teamPreview"):
        request_type = "teampreview"
        forced = []
    elif side_request.get("forceSwitch") is not None:
        request_type = "switch"
        forced = [bool(value) for value in side_request.get("forceSwitch") or []]
    elif side_request.get("active") is not None:
        request_type = "move"
        forced = []
    else:
        # Keep unexpected request shapes visible rather than treating them as
        # an actionable move.  This makes a serialization/API drift fail the
        # boundary check instead of silently comparing different decisions.
        request_type = str(side_payload.get("requestState") or summary.get("requestState") or "wait")
        forced = []
    return {
        "turn": int(summary.get("turn") or 0),
        "request_type": request_type,
        "force_switch": forced,
        "terminal": bool(summary.get("ended")),
    }


def _boundary_mismatches(left: Mapping[str, Any] | None, right: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return explicit mismatches for the synchronized agent boundary."""

    if left is None or right is None:
        return {"missing_boundary": True}
    mismatches: dict[str, Any] = {}
    for field in ("turn", "request_type", "force_switch", "terminal"):
        if left.get(field) != right.get(field):
            mismatches[field] = {"original": left.get(field), "mirrored": right.get(field)}
    return mismatches


def _advance_to_agent_boundary(
    bridge: ShowdownBattleBridge,
    *,
    agent_side: str,
    max_auto_steps: int = 8,
) -> dict[str, Any]:
    """Advance a clone through side-specific waits to its next decision.

    After a fixed joint choice, Showdown may leave the agent's side at a
    ``wait`` request while the opponent still has an actionable request (for
    example after a partial faint/replacement).  ``auto`` commits the pending
    simulator choices using the already-seeded Battle object.  We stop as soon
    as the agent has a move/switch/preview request or the battle is terminal,
    and retain every auto step for diagnosis.  A bounded loop prevents a
    malformed simulator state from hanging the audit.
    """

    if max_auto_steps < 0:
        raise ValueError("max_auto_steps must be non-negative")
    steps: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    while True:
        request = bridge.request()
        summary = request.get("summary") or {}
        boundary = _request_boundary(request, agent_side)
        state_hash = str((summary.get("stateHash") or ""))
        key = (str(boundary.get("turn")), str(boundary.get("request_type")), state_hash)
        if boundary["terminal"] or boundary["request_type"] != "wait":
            return {
                "request": request,
                "boundary": boundary,
                "auto_steps": steps,
                "synchronized": True,
                "sync_error": None,
            }
        if len(steps) >= max_auto_steps:
            return {
                "request": request,
                "boundary": boundary,
                "auto_steps": steps,
                "synchronized": False,
                "sync_error": "max_auto_steps_exceeded",
            }
        if key in seen:
            return {
                "request": request,
                "boundary": boundary,
                "auto_steps": steps,
                "synchronized": False,
                "sync_error": "boundary_did_not_advance",
            }
        seen.add(key)
        before = bridge.snapshot()
        try:
            response = bridge.auto()
        except Exception as exc:  # pragma: no cover - simulator transport path
            return {
                "request": request,
                "boundary": boundary,
                "auto_steps": steps,
                "synchronized": False,
                "sync_error": repr(exc),
            }
        after = bridge.snapshot()
        steps.append(
            {
                "before_state_hash": before.get("state_hash"),
                "after_state_hash": after.get("state_hash"),
                "summary": response.get("summary"),
            }
        )


def _volatile_normalize(value: Any, *, key: str = "") -> Any:
    """Normalize side labels and remove wall-clock log markers."""

    if isinstance(value, Mapping):
        return {
            str(mapped): _volatile_normalize(raw, key=str(mapped))
            for mapped, raw in value.items()
        }
    if isinstance(value, list):
        values = [_volatile_normalize(item, key=key) for item in value]
        if key == "log":
            values = [item for item in values if not str(item).startswith("|t:|")]
        return values
    if isinstance(value, tuple):
        return [_volatile_normalize(item, key=key) for item in value]
    if isinstance(value, str):
        return swap_side_identifier(value)
    return value


def _strip_volatile(value: Any, *, key: str = "") -> Any:
    """Remove wall-clock markers without changing side labels."""

    if isinstance(value, Mapping):
        return {str(mapped): _strip_volatile(raw, key=str(mapped)) for mapped, raw in value.items()}
    if isinstance(value, list):
        values = [_strip_volatile(item, key=key) for item in value]
        if key == "log":
            values = [item for item in values if not str(item).startswith("|t:|")]
        return values
    if isinstance(value, tuple):
        return [_strip_volatile(item, key=key) for item in value]
    return value


def _normalized_mirror_state(original: Any, mirrored: Any) -> tuple[Any, Any]:
    """Put both post-turn snapshots into the same side-normalized frame."""

    # The original frame is transformed into the mirror's side labels.  The
    # mirrored frame is already in those labels.  Keeping this operation
    # explicit makes the comparison independent of which player was the agent.
    return _strip_volatile(mirror_snapshot(original)), _strip_volatile(mirrored)


def _trace_choices(trace: list[Mapping[str, Any]]) -> list[tuple[Any, Any]]:
    return [
        (event.get("agent_choice"), event.get("opponent_choice"))
        for event in trace
    ]


def _outcome_signature(outcome) -> dict[str, Any]:
    payload = _outcome_payload(outcome)
    return {
        "return_value": payload.get("return_value"),
        "terminal": payload.get("terminal"),
        "censored": payload.get("censored"),
        "terminal_status": payload.get("terminal_status"),
        "realized_horizon": payload.get("realized_horizon"),
        "state_hash": payload.get("state_hash"),
        "prng_seed": payload.get("prng_seed"),
    }


def _paired_return_difference(original: Any, mirrored: Any) -> float | None:
    """Return mirrored-agent minus original-agent terminal return.

    ``mirror_source`` swaps both teams and the perspective side, so the two
    values are expected to be equal under a correct mirror—not opposite signs.
    """

    left = original.return_value if original.terminal and not original.censored else None
    right = mirrored.return_value if mirrored.terminal and not mirrored.censored else None
    if left is None or right is None:
        return None
    return float(right) - float(left)


def _seed_for(source_hash: str, action_choice: str, index: int, original: Any) -> Any:
    """Return a stable four-word Showdown seed, retaining seed zero when possible."""

    if index == 0 and original is not None:
        return original
    digest = hashlib.sha256(
        f"{source_hash}|{action_choice}|mirror-control|{index}".encode("utf-8")
    ).digest()
    return [int.from_bytes(digest[offset : offset + 4], "big") for offset in range(0, 16, 4)]


def _callback_reset(callbacks: tuple[Any, ...]) -> None:
    for callback in callbacks[:2]:
        reset = getattr(callback, "reset", None)
        if callable(reset):
            reset()


def _run_rollout(
    bridge: ShowdownBattleBridge,
    backend: ShowdownForkBackend,
    sample: ForkSample,
    *,
    registry: PolicyRegistry,
    typed_vocab: Path,
    feature_contract: dict[str, Any],
    meta_db: MetaDatabase,
    policy_device: str,
    seed: Any,
    horizon: int,
    wall_clock_cap: float,
    adapter_cache: dict[str, Any],
) -> tuple[Any, list[dict[str, Any]]]:
    if sample.source is None or sample.source.snapshot is None or sample.candidate is None:
        raise ValueError("mirror control requires a source snapshot and candidate")
    bridge.restore(sample.source.snapshot)
    callbacks = _callbacks(
        bridge=bridge,
        sample=sample,
        registry=registry,
        typed_vocab=typed_vocab,
        feature_contract=feature_contract,
        meta_db=meta_db,
        policy_device=policy_device,
        adapter_cache=adapter_cache,
    )
    _callback_reset(callbacks)
    trace: list[dict[str, Any]] = []
    outcome = backend.rollout(
        sample.candidate.choice,
        agent_side=sample.source.agent_side,
        agent_policy=callbacks[0],
        opponent_policy=callbacks[1],
        horizon=horizon,
        prng_seed=seed,
        wall_clock_cap_s=wall_clock_cap,
        trace=trace,
    )
    return outcome, trace


def _fixed_one_turn(
    bridge: ShowdownBattleBridge,
    *,
    snapshot: Any,
    seed: Any,
    choices: Mapping[str, str],
    agent_side: str = "p1",
    max_auto_steps: int = 8,
) -> dict[str, Any]:
    """Apply one fixed joint choice and sync to the next agent boundary."""

    bridge.restore(snapshot)
    bridge.reseed(seed)
    before = bridge.snapshot()
    request = bridge.request()
    accepted: dict[str, bool] = {}
    errors: dict[str, Any] = {}
    for side in ("p1", "p2"):
        side_payload = _side_request(request, side)
        if not side_payload or not side_payload.get("requestState"):
            continue
        choice = str(choices.get(side) or "pass")
        response = bridge.choose(side, choice)
        accepted[side] = bool(response.get("accepted"))
        if not response.get("accepted"):
            errors[side] = response.get("choice_errors")
    sync = _advance_to_agent_boundary(
        bridge,
        agent_side=agent_side,
        max_auto_steps=max_auto_steps,
    )
    after_request = sync["request"]
    after = bridge.snapshot()
    before_state = before.get("state") or {}
    after_state = after.get("state") or {}
    before_log = list(before_state.get("log") or []) if isinstance(before_state, Mapping) else []
    after_log = list(after_state.get("log") or []) if isinstance(after_state, Mapping) else []
    return {
        "before_state_hash": before.get("state_hash"),
        "before_prng_seed": (before.get("state") or {}).get("prngSeed"),
        "request": request,
        "choices": dict(choices),
        "accepted": accepted,
        "errors": errors,
        "after_state_hash": after.get("state_hash"),
        "after_prng_seed": (after.get("state") or {}).get("prngSeed"),
        "after_request": after_request,
        "after_snapshot": after_state,
        "event_lines": after_log[len(before_log) :],
        "agent_boundary": sync["boundary"],
        "synchronized": bool(sync["synchronized"]),
        "sync_error": sync["sync_error"],
        "sync_auto_steps": sync["auto_steps"],
    }


def _first_post_turn_comparison(original: Mapping[str, Any], mirrored: Mapping[str, Any]) -> dict[str, Any]:
    left_state, right_state = _normalized_mirror_state(
        original.get("after_snapshot"), mirrored.get("after_snapshot")
    )
    # Requests are side-indexed structures just like serialized snapshots.
    # Mirror the original request once, then compare it with the mirrored
    # request.  A string-only side substitution would leave the ``sides``
    # array in the original order and report a false divergence.
    left_request = _strip_volatile(mirror_snapshot(original.get("after_request")))
    right_request = _strip_volatile(mirrored.get("after_request"))
    # Prefer the explicitly captured first-turn event lines.  If a caller
    # supplies only snapshots (as the unit-level control does), read the raw
    # logs before applying the side transform; ``left_state`` is already
    # normalized and must not be swapped a second time.
    left_log = original.get("event_lines")
    right_log = mirrored.get("event_lines")
    if left_log is None:
        left_snapshot = original.get("after_snapshot")
        left_log = (left_snapshot or {}).get("log") if isinstance(left_snapshot, Mapping) else None
    if right_log is None:
        right_snapshot = mirrored.get("after_snapshot")
        right_log = (right_snapshot or {}).get("log") if isinstance(right_snapshot, Mapping) else None
    # The original event is moved into the mirrored side labels; the mirrored
    # event is already in those labels.  Swapping both sides would undo the
    # normalization and manufacture a false divergence.
    left_log = _strip_volatile(
        [
            normalize_split_event_line(swap_side_identifier(str(line)))
            for line in left_log or []
        ],
        key="log",
    )
    right_log = _strip_volatile(
        [normalize_split_event_line(str(line)) for line in right_log or []],
        key="log",
    )
    state_equal = _json_key(left_state) == _json_key(right_state)
    request_equal = _json_key(left_request) == _json_key(right_request)
    event_equal = _json_key(left_log) == _json_key(right_log)
    state_diffs = _json_pointer_diffs(left_state, right_state, domain="state")
    request_diffs = _json_pointer_diffs(left_request, right_request, domain="request")
    event_diffs = _json_pointer_diffs(left_log, right_log, domain="event")
    boundary_left = original.get("agent_boundary")
    boundary_right = mirrored.get("agent_boundary")
    boundary_mismatch = _boundary_mismatches(boundary_left, boundary_right) if (
        boundary_left is not None or boundary_right is not None
    ) else {}
    boundary_equal = (
        None
        if boundary_left is None and boundary_right is None
        else bool(boundary_left is not None and boundary_right is not None and not boundary_mismatch)
    )
    if boundary_mismatch:
        first_divergence = "boundary_sync"
    elif state_equal and request_equal and event_equal:
        first_divergence = None
    elif not request_equal:
        first_divergence = "request_event"
    elif not event_equal:
        first_divergence = "simulator_event"
    else:
        first_divergence = "state_transform"
    return {
        "normalized_state_equal": state_equal,
        "normalized_request_equal": request_equal,
        "normalized_event_equal": event_equal,
        "normalized_state_diffs": state_diffs,
        "normalized_request_diffs": request_diffs,
        "normalized_event_diffs": event_diffs,
        "agent_boundary_original": boundary_left,
        "agent_boundary_mirrored": boundary_right,
        "agent_boundary_equal": boundary_equal,
        "agent_boundary_mismatches": boundary_mismatch,
        "synchronized_original": bool(original.get("synchronized", boundary_left is not None)),
        "synchronized_mirrored": bool(mirrored.get("synchronized", boundary_right is not None)),
        "first_divergence": first_divergence,
        "signed_prng_equal": original.get("after_prng_seed") == mirrored.get("after_prng_seed"),
        "original_after_state_hash": original.get("after_state_hash"),
        "mirrored_after_state_hash": mirrored.get("after_state_hash"),
    }


def _rebuild_packet(
    bridge: ShowdownBattleBridge,
    *,
    snapshot: Any,
    battle_id: str,
    typed_vocab: Path,
    feature_contract: dict[str, Any],
    meta_db: MetaDatabase,
    agent_side: str,
) -> dict[str, Any]:
    """Rebuild the first-person post-turn packet from a serialized state."""

    bridge.restore(snapshot)
    rebuilt, _view, _mask0, _mask1, _request = _view_and_source(
        bridge,
        battle_id=battle_id,
        state_index=0,
        history=[],
        typed_vocab=typed_vocab,
        feature_contract=feature_contract,
        meta_db=meta_db,
        agent_side=agent_side,
    )
    return _packet(rebuilt)


def _bootstrap_ci(values: list[float], *, seed: int, draws: int = 2000) -> list[float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 1:
        value = float(array[0])
        return [value, value]
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(draws, len(array)), replace=True).mean(axis=1)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def _pick_rows(samples: list[ForkSample], sources: list[Any], per_source: int) -> list[ForkSample]:
    source_hashes = {source.source_state_hash for source in sources}
    by_source: dict[str, list[ForkSample]] = defaultdict(list)
    for sample in samples:
        if sample.source_state_hash in source_hashes and sample.candidate is not None:
            by_source[sample.source_state_hash].append(sample)
    rows: list[ForkSample] = []
    for source in sources:
        candidates = sorted(
            by_source.get(source.source_state_hash, []),
            key=lambda row: (
                str(row.opponent_policy_id),
                str(row.candidate.choice if row.candidate else ""),
                _json_key(row.prng_seed),
            ),
        )
        rows.extend(candidates[: max(1, per_source)])
    return rows


def _code_hash() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        ROOT / "scripts" / "run_counterfactual_mirrored_validation_fresh.py",
        ROOT / "src" / "doubles" / "rl" / "state_fork_collector.py",
        ROOT / "src" / "doubles" / "rl" / "symmetry.py",
    ):
        digest.update(str(path.relative_to(ROOT)).replace("\\", "/").encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--source-count", type=int, default=8)
    parser.add_argument("--candidates-per-source", type=int, default=1)
    parser.add_argument("--future-seeds", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--wall-clock-cap", type=float, default=60.0)
    parser.add_argument(
        "--max-sync-auto-steps",
        type=int,
        default=8,
        help="Maximum automatic simulator commits while advancing a side-specific wait",
    )
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.source_count, args.candidates_per_source, args.future_seeds, args.horizon) <= 0:
        raise SystemExit("source-count, candidates-per-source, future-seeds, and horizon must be positive")
    if args.max_sync_auto_steps < 0:
        raise SystemExit("max-sync-auto-steps must be non-negative")
    for name in ("forks", "typed_vocab", "policy_registry", "pin"):
        path = Path(getattr(args, name)).resolve()
        if not path.is_file():
            raise SystemExit(f"required artifact not found: {path}")
        setattr(args, name, path)
    args.simulator_root = args.simulator_root.resolve()
    args.out_dir = args.out_dir.resolve()
    samples = load_jsonl(args.forks)
    pin = SimulatorPin.from_file(args.pin)
    assert_artifact_simulator_pin(samples, pin)
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    sources = select_sources(samples, args.source_count)
    rows = _pick_rows(samples, sources, args.candidates_per_source)
    if not rows:
        raise SystemExit("no candidate rows found for selected sources")
    contracts = [source.feature_contract for source in sources if source.feature_contract]
    feature_contract = dict(contracts[0]) if contracts else build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=True,
    )
    meta_db = MetaDatabase(live_fetch=False)
    adapter_cache: dict[str, Any] = {}
    backend = None
    same_side_records: list[dict[str, Any]] = []
    one_turn_records: list[dict[str, Any]] = []
    distribution_records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        backend = ShowdownForkBackend(bridge, wall_clock_cap_s=None)
        for index, sample in enumerate(rows):
            source = sample.source
            if source is None or source.snapshot is None or sample.candidate is None:
                continue
            try:
                # Same-side exact replay, repeated under the identical source,
                # action, and future seed.
                seed = _seed_for(source.source_state_hash, sample.candidate.choice, 0, sample.prng_seed)
                repeats = []
                for _repeat in range(2):
                    outcome, trace = _run_rollout(
                        bridge,
                        backend,
                        sample,
                        registry=registry,
                        typed_vocab=args.typed_vocab,
                        feature_contract=feature_contract,
                        meta_db=meta_db,
                        policy_device=args.policy_device,
                        seed=seed,
                        horizon=args.horizon,
                        wall_clock_cap=args.wall_clock_cap,
                        adapter_cache=adapter_cache,
                    )
                    repeats.append({"outcome": _outcome_signature(outcome), "choices": _trace_choices(trace)})
                same_side_records.append(
                    {
                        "source_state_hash": source.source_state_hash,
                        "candidate": sample.candidate.to_dict(),
                        "prng_seed": seed,
                        "repeats": repeats,
                        "exact_outcome_match": repeats[0]["outcome"] == repeats[1]["outcome"],
                        "continuation_choice_match": repeats[0]["choices"] == repeats[1]["choices"],
                    }
                )

                # Build a fresh mirrored source and obtain the first opponent
                # command before either side acts.  The lockstep control then
                # applies these two commands to both sides without policy
                # callbacks, so continuation behavior cannot be the cause of a
                # first-turn mismatch.
                bridge.restore(source.snapshot)
                mirrored = mirror_source(
                    source,
                    bridge=bridge,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                )
                original_callbacks = _callbacks(
                    bridge=bridge,
                    sample=sample,
                    registry=registry,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                    policy_device=args.policy_device,
                    adapter_cache=adapter_cache,
                )
                _callback_reset(original_callbacks)
                bridge.restore(source.snapshot)
                bridge.reseed(seed)
                original_request = bridge.request()
                opponent_side = _opposite_side(source.agent_side)
                opponent_callback = original_callbacks[1]
                opponent_choice = str(opponent_callback(original_request) or "pass")
                agent_choice = sample.candidate.choice
                original_lockstep = _fixed_one_turn(
                    bridge,
                    snapshot=source.snapshot,
                    seed=seed,
                    choices={source.agent_side: agent_choice, opponent_side: opponent_choice},
                    agent_side=source.agent_side,
                    max_auto_steps=args.max_sync_auto_steps,
                )
                mirrored_sample = replace(
                    sample,
                    source_state_hash=mirrored.source_state_hash,
                    source_state_id=mirrored.source_state_id,
                    source=mirrored,
                    team_provenance=mirrored.team_provenance,
                )
                mirrored_lockstep = _fixed_one_turn(
                    bridge,
                    snapshot=mirrored.snapshot,
                    seed=seed,
                    choices={
                        # mirror_snapshot swaps the teams' side labels.  The
                        # original agent command therefore belongs to the
                        # mirrored agent side, and the original opponent
                        # command belongs to the mirrored opponent side.
                        mirrored.agent_side: agent_choice,
                        _opposite_side(mirrored.agent_side): opponent_choice,
                    },
                    agent_side=mirrored.agent_side,
                    max_auto_steps=args.max_sync_auto_steps,
                )
                comparison = _first_post_turn_comparison(original_lockstep, mirrored_lockstep)
                # A packet is comparable only after both clones have reached
                # the same agent-facing turn/request/forced-switch boundary.
                # Terminal-vs-actionable pairs are retained as boundary
                # diagnostics, but must not be counted as packet mismatches.
                packet_comparable = comparison.get("agent_boundary_equal") is True
                packet_error = None
                original_packet = None
                mirrored_packet = None
                packet_equal: bool | None = None
                packet_diffs = None
                if packet_comparable:
                    try:
                        original_packet = _rebuild_packet(
                            bridge,
                            snapshot=original_lockstep["after_snapshot"],
                            battle_id=source.battle_id or source.source_state_hash,
                            typed_vocab=args.typed_vocab,
                            feature_contract=feature_contract,
                            meta_db=meta_db,
                            agent_side=source.agent_side,
                        )
                        mirrored_packet = _rebuild_packet(
                            bridge,
                            snapshot=mirrored_lockstep["after_snapshot"],
                            battle_id=mirrored.battle_id or mirrored.source_state_hash,
                            typed_vocab=args.typed_vocab,
                            feature_contract=feature_contract,
                            meta_db=meta_db,
                            agent_side=mirrored.agent_side,
                        )
                        packet_equal = _json_key(original_packet) == _json_key(mirrored_packet)
                        packet_diffs = _json_pointer_diffs(
                            original_packet,
                            mirrored_packet,
                            domain="model_packet",
                        )
                    except Exception as exc:  # pragma: no cover - simulator packet path
                        packet_equal = False
                        packet_error = repr(exc)
                else:
                    packet_error = "agent_boundary_mismatch"
                state_diffs = comparison.get("normalized_state_diffs") or {}
                state_pointers = list(state_diffs.get("pointers") or [])
                bookkeeping_pointers = [
                    entry
                    for entry in state_pointers
                    if entry.get("category") == "serialization_bookkeeping"
                ]
                comparison.update(
                    {
                        "post_turn_packet_equal": packet_equal,
                        "post_turn_packet_comparable": packet_comparable,
                        "post_turn_packet_error": packet_error,
                        "post_turn_packet_diffs": packet_diffs,
                        "fields_excluded_from_model_packet": {
                            "known_serialization_bookkeeping_count": int(
                                state_diffs.get("categories", {}).get("serialization_bookkeeping", 0)
                            ),
                            "known_serialization_bookkeeping_pointers": bookkeeping_pointers,
                            "all_state_diff_pointers_when_packet_equal": (
                                state_pointers if packet_equal else []
                            ),
                            "state_diff_total_when_packet_equal": (
                                state_diffs.get("total") if packet_equal else None
                            ),
                            "note": (
                                "A packet match proves these state differences are not represented in the rebuilt "
                                "agent observation; packet mismatches are reported separately above."
                            ),
                        },
                    }
                )
                one_turn_records.append(
                    {
                        "source_state_hash": source.source_state_hash,
                        "mirrored_source_state_hash": mirrored.source_state_hash,
                        "candidate": sample.candidate.to_dict(),
                        "fixed_choices_original": original_lockstep["choices"],
                        "fixed_choices_mirrored": mirrored_lockstep["choices"],
                        "accepted_original": original_lockstep["accepted"],
                        "accepted_mirrored": mirrored_lockstep["accepted"],
                        "errors_original": original_lockstep["errors"],
                        "errors_mirrored": mirrored_lockstep["errors"],
                        "synchronized_original": original_lockstep["synchronized"],
                        "synchronized_mirrored": mirrored_lockstep["synchronized"],
                        "sync_error_original": original_lockstep["sync_error"],
                        "sync_error_mirrored": mirrored_lockstep["sync_error"],
                        "sync_auto_steps_original": len(original_lockstep["sync_auto_steps"]),
                        "sync_auto_steps_mirrored": len(mirrored_lockstep["sync_auto_steps"]),
                        "comparison": comparison,
                    }
                )

                # Paired common-random-number distributions.  mirror_source
                # swaps both physical teams *and* the agent_side, so both
                # outcomes are already in the same agent perspective.  An
                # equivalent result therefore has mirrored_return ==
                # original_return; use mirrored - original as the residual.
                # Keep censored draws explicit and bootstrap signed residuals,
                # not absolute errors.
                for seed_index in range(args.future_seeds):
                    future_seed = _seed_for(
                        source.source_state_hash,
                        sample.candidate.choice,
                        seed_index,
                        sample.prng_seed,
                    )
                    original_outcome, _ = _run_rollout(
                        bridge,
                        backend,
                        sample,
                        registry=registry,
                        typed_vocab=args.typed_vocab,
                        feature_contract=feature_contract,
                        meta_db=meta_db,
                        policy_device=args.policy_device,
                        seed=future_seed,
                        horizon=args.horizon,
                        wall_clock_cap=args.wall_clock_cap,
                        adapter_cache=adapter_cache,
                    )
                    mirror_callbacks_sample = replace(
                        sample,
                        source_state_hash=mirrored.source_state_hash,
                        source_state_id=mirrored.source_state_id,
                        source=mirrored,
                        team_provenance=mirrored.team_provenance,
                    )
                    mirrored_outcome, _ = _run_rollout(
                        bridge,
                        backend,
                        mirror_callbacks_sample,
                        registry=registry,
                        typed_vocab=args.typed_vocab,
                        feature_contract=feature_contract,
                        meta_db=meta_db,
                        policy_device=args.policy_device,
                        seed=future_seed,
                        horizon=args.horizon,
                        wall_clock_cap=args.wall_clock_cap,
                        adapter_cache=adapter_cache,
                    )
                    return_difference = _paired_return_difference(
                        original_outcome,
                        mirrored_outcome,
                    )
                    distribution_records.append(
                        {
                            "source_state_hash": source.source_state_hash,
                            "mirrored_source_state_hash": mirrored.source_state_hash,
                            "candidate": sample.candidate.to_dict(),
                            "seed_index": seed_index,
                            "prng_seed": future_seed,
                            "original": _outcome_signature(original_outcome),
                            "mirrored": _outcome_signature(mirrored_outcome),
                            "mirrored_minus_original_return": return_difference,
                            # Compatibility alias retained for consumers of
                            # the earlier report; its semantics are now
                            # equal-perspective (mirrored - original), not a
                            # zero-sum side-return sum.
                            "signed_return_difference": return_difference,
                        }
                    )
                if (index + 1) % 4 == 0:
                    print(f"[mirror-controls] {index + 1}/{len(rows)} rows", flush=True)
            except Exception as exc:  # pragma: no cover - simulator failure path
                failures.append(
                    {
                        "source_state_hash": source.source_state_hash,
                        "candidate": sample.candidate.to_dict() if sample.candidate else None,
                        "error": repr(exc),
                    }
                )

    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in distribution_records:
        value = row.get("mirrored_minus_original_return")
        if value is not None:
            grouped[(str(row["source_state_hash"]), str(row["candidate"].get("choice")))].append(float(value))
    group_reports = []
    for (source_hash, choice), values in sorted(grouped.items()):
        group_reports.append(
            {
                "source_state_hash": source_hash,
                "choice": choice,
                "seed_count": len(values),
                "return_difference_mean": float(np.mean(values)),
                "return_difference_ci": _bootstrap_ci(values, seed=17 + len(group_reports), draws=args.bootstrap),
                "censored_count": sum(
                    1
                    for row in distribution_records
                    if row["source_state_hash"] == source_hash
                    and row["candidate"].get("choice") == choice
                    and row.get("mirrored_minus_original_return") is None
                ),
            }
        )
    return_difference_values = [
        float(row["mirrored_minus_original_return"])
        for row in distribution_records
        if row.get("mirrored_minus_original_return") is not None
    ]
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_forks": str(args.forks),
        "input_forks_sha256": _sha256(args.forks),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "policy_registry": str(args.policy_registry),
        "policy_registry_sha256": registry.registry_sha256,
        "target_policy_id": registry.target_policy_id,
        "simulator_pin": str(args.pin),
        "simulator_commit": pin.commit,
        "simulator_dist_sha256": pin.dist_sha256,
        "controls_code_sha256": _code_hash(),
        "source_states_requested": args.source_count,
        "source_states_selected": len(sources),
        "rows_selected": len(rows),
        "future_seeds_per_row": args.future_seeds,
        "horizon_requested": args.horizon,
        "wall_clock_cap_s": args.wall_clock_cap,
        "max_sync_auto_steps": args.max_sync_auto_steps,
        "same_side": {
            "rows": len(same_side_records),
            "exact_outcome_matches": sum(bool(row["exact_outcome_match"]) for row in same_side_records),
            "exact_outcome_match_rate": (
                sum(bool(row["exact_outcome_match"]) for row in same_side_records) / len(same_side_records)
                if same_side_records
                else None
            ),
            "continuation_choice_matches": sum(bool(row["continuation_choice_match"]) for row in same_side_records),
            "records": same_side_records,
        },
        "one_turn_lockstep": {
            "rows": len(one_turn_records),
            "accepted_both_sides": sum(
                bool(row["accepted_original"].get("p1"))
                and bool(row["accepted_original"].get("p2"))
                and bool(row["accepted_mirrored"].get("p1"))
                and bool(row["accepted_mirrored"].get("p2"))
                for row in one_turn_records
            ),
            "normalized_state_match_rate": (
                sum(bool(row["comparison"]["normalized_state_equal"]) for row in one_turn_records) / len(one_turn_records)
                if one_turn_records
                else None
            ),
            "normalized_request_match_rate": (
                sum(bool(row["comparison"]["normalized_request_equal"]) for row in one_turn_records) / len(one_turn_records)
                if one_turn_records
                else None
            ),
            "normalized_event_match_rate": (
                sum(bool(row["comparison"]["normalized_event_equal"]) for row in one_turn_records) / len(one_turn_records)
                if one_turn_records
                else None
            ),
            "post_turn_packet_match_rate": (
                sum(
                    bool(row["comparison"].get("post_turn_packet_equal"))
                    for row in one_turn_records
                    if row["comparison"].get("post_turn_packet_comparable")
                )
                / sum(
                    bool(row["comparison"].get("post_turn_packet_comparable"))
                    for row in one_turn_records
                )
                if any(row["comparison"].get("post_turn_packet_comparable") for row in one_turn_records)
                else None
            ),
            "post_turn_packet_comparable_rows": sum(
                bool(row["comparison"].get("post_turn_packet_comparable"))
                for row in one_turn_records
            ),
            "post_turn_packet_incomparable_rows": sum(
                not bool(row["comparison"].get("post_turn_packet_comparable"))
                for row in one_turn_records
            ),
            "post_turn_packet_mismatch_rows": sum(
                row["comparison"].get("post_turn_packet_comparable")
                and row["comparison"].get("post_turn_packet_equal") is False
                for row in one_turn_records
            ),
            "synchronized_original_rate": (
                sum(bool(row.get("synchronized_original")) for row in one_turn_records) / len(one_turn_records)
                if one_turn_records
                else None
            ),
            "synchronized_mirrored_rate": (
                sum(bool(row.get("synchronized_mirrored")) for row in one_turn_records) / len(one_turn_records)
                if one_turn_records
                else None
            ),
            "agent_boundary_match_rate": (
                sum(bool(row["comparison"].get("agent_boundary_equal")) for row in one_turn_records) / len(one_turn_records)
                if one_turn_records
                else None
            ),
            "agent_boundary_mismatch_fields": dict(
                sorted(
                    {
                        field: sum(
                            field in (row["comparison"].get("agent_boundary_mismatches") or {})
                            for row in one_turn_records
                        )
                        for field in ("turn", "request_type", "force_switch", "terminal", "missing_boundary")
                    }.items()
                )
            ),
            "first_divergence_counts": dict(
                sorted(
                    {
                        kind: sum(row["comparison"]["first_divergence"] == kind for row in one_turn_records)
                        for kind in {row["comparison"]["first_divergence"] for row in one_turn_records if row["comparison"]["first_divergence"]}
                    }.items()
                )
            ),
            "records": one_turn_records,
        },
        "distributional_equivalence": {
            "paired_rows": len(distribution_records),
            "return_difference_observations": len(return_difference_values),
            "censored_pairs": sum(
                row.get("mirrored_minus_original_return") is None
                for row in distribution_records
            ),
            "return_difference_mean": (
                float(np.mean(return_difference_values)) if return_difference_values else None
            ),
            "return_difference_ci": _bootstrap_ci(
                return_difference_values,
                seed=991,
                draws=args.bootstrap,
            ),
            # Backward-compatible names for consumers of v3.  These aliases
            # intentionally carry the corrected equal-perspective residual.
            "signed_return_observations": len(return_difference_values),
            "signed_return_mean": (
                float(np.mean(return_difference_values)) if return_difference_values else None
            ),
            "signed_return_ci": _bootstrap_ci(
                return_difference_values,
                seed=991,
                draws=args.bootstrap,
            ),
            "equivalence_null": "mirrored_agent_return - original_agent_return = 0",
            "return_difference_definition": "mirrored agent-perspective return minus original agent-perspective return",
            "group_reports": group_reports,
        },
        "failures": failures,
        "status": "completed" if not failures else "incomplete",
        "promotion": "diagnostic_only_disconnected_from_q_reranking_ppo_and_live_play",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "mirror_controls_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(report_path),
                "status": report["status"],
                "same_side_exact_rate": report["same_side"]["exact_outcome_match_rate"],
                "one_turn_state_rate": report["one_turn_lockstep"]["normalized_state_match_rate"],
                "return_difference_ci": report["distributional_equivalence"]["return_difference_ci"],
                "failures": len(failures),
            },
            indent=2,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
