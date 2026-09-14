"""Snapshot-backed causal forks for marginal-selector override events.

The websocket battle canary records the model packet and both canonical
choices, but poke-env does not expose Showdown's internal Battle object.
This module bridges that boundary explicitly: an operator (or a
simulator-backed collector) supplies a Battle.toJSON() snapshot for each
queued override, and the pinned simulator replays the baseline and selected
choices under common future seeds. Missing snapshots remain pending instead
of being replaced by an inferred or packet-only state.

The pure parsing helpers are intentionally kept separate from the simulator
runner. They make the queue format testable and allow future canary drivers to
attach an inline snapshot without importing the Node bridge.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from src.doubles.rl.state_fork_collector import (
    CounterfactualCandidate,
    CounterfactualSource,
    ForkSample,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    StateForkCollector,
    verify_simulator_pin,
    write_jsonl,
)


def normalize_showdown_choice(value: Any) -> str | None:
    """Return a bridge-ready choice payload without a /choose prefix."""

    if value is None:
        return None
    text = str(value).strip()
    if text.lower().startswith("/choose "):
        text = text[len("/choose ") :].strip()
    return text or None


def override_event_id(event: Mapping[str, Any]) -> str:
    """Build a stable key for mapping a queue row to a raw snapshot.

    New queue rows may carry event_id directly. The fallback is stable for
    historical artifacts and uses all fields that identify a decision in the
    canary trace. It deliberately does not use a mutable list index.
    """

    explicit = event.get("event_id")
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    source = event.get("source")
    source = source if isinstance(source, Mapping) else event
    battle_tag = str(source.get("battle_tag") or source.get("battle_id") or "unknown-battle")
    decision_index = source.get("trace_decision_index", source.get("decision_index", "?"))
    fingerprint = str(source.get("request_fingerprint") or source.get("fingerprint") or "?")
    return f"{battle_tag}|decision={decision_index}|fingerprint={fingerprint}"


def load_override_events(path: Path | str) -> list[dict[str, Any]]:
    """Load a JSONL queue or a JSON array/object containing queue rows."""

    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"override event queue not found: {path}")
    text = path.read_text(encoding="utf-8")
    rows: Any
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text)
        if isinstance(rows, Mapping):
            rows = rows.get("events", rows.get("rows", rows))
    if not isinstance(rows, list):
        raise ValueError("override event queue must be a JSON array or JSONL")
    output: list[dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"override event at row {index} is not an object")
        event = dict(row)
        event.setdefault("event_id", override_event_id(event))
        output.append(event)
    return output


def _register_snapshot_entry(index: dict[str, Any], key: Any, value: Any) -> None:
    if key is None or not str(key).strip():
        return
    index[str(key).strip()] = value


def load_snapshot_index(path: Path | str) -> dict[str, Any]:
    """Load event-id to snapshot, envelope, or path entries.

    Supported forms are a JSON object mapping IDs to values, a JSON object with
    snapshots/entries/events, or JSONL rows containing event_id and either
    snapshot, state, or path. Relative paths are resolved by
    resolve_event_snapshot against this index file's parent.
    """

    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"snapshot index not found: {path}")
    text = path.read_text(encoding="utf-8")
    entries: Any
    if path.suffix.lower() == ".jsonl":
        entries = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        entries = json.loads(text)

    index: dict[str, Any] = {"__base_dir": str(path.parent)}
    if isinstance(entries, Mapping):
        for field in ("snapshots", "entries", "events"):
            nested = entries.get(field)
            if isinstance(nested, (Mapping, list)):
                entries = nested
                break
        else:
            for key, value in entries.items():
                if key != "__base_dir":
                    _register_snapshot_entry(index, key, value)
            return index
    if isinstance(entries, list):
        for row in entries:
            if not isinstance(row, Mapping):
                raise ValueError("snapshot index list entries must be objects")
            key = row.get("event_id") or row.get("id")
            if key is None:
                key = override_event_id(row)
            value: Any = row
            if "path" in row and len(row) <= 3:
                value = row.get("path")
            elif "snapshot" not in row and "state" in row:
                value = {"snapshot": row.get("state"), "source": row.get("source")}
            _register_snapshot_entry(index, key, value)
        return index
    raise ValueError("snapshot index must be a JSON object, array, or JSONL")


def _load_snapshot_value(value: Any, *, base_dir: Path) -> Any:
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_absolute():
            path = base_dir / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"snapshot path does not exist: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    return value


def _unwrap_snapshot(value: Any) -> tuple[Any, Mapping[str, Any] | None, str | None]:
    """Return raw state, optional source metadata, and an optional reference."""

    if isinstance(value, Mapping):
        reference = value.get("path") if isinstance(value.get("path"), str) else None
        if "snapshot" in value:
            source = value.get("source") or value.get("metadata")
            return value.get("snapshot"), source if isinstance(source, Mapping) else None, reference
        if "raw_snapshot" in value:
            source = value.get("source") or value.get("metadata")
            return value.get("raw_snapshot"), source if isinstance(source, Mapping) else None, reference
        if "state" in value and isinstance(value.get("state"), Mapping):
            source = value.get("source") or value.get("metadata")
            return value.get("state"), source if isinstance(source, Mapping) else None, reference
    return value, None, None


def _event_snapshot_keys(event: Mapping[str, Any]) -> tuple[str, ...]:
    source = event.get("source")
    source = source if isinstance(source, Mapping) else {}
    keys: list[str] = [override_event_id(event)]
    battle_tag = source.get("battle_tag") or source.get("battle_id")
    decision = source.get("trace_decision_index", source.get("decision_index"))
    fingerprint = source.get("request_fingerprint") or source.get("fingerprint")
    if battle_tag is not None and decision is not None:
        keys.append(f"{battle_tag}:{decision}")
    if fingerprint:
        keys.append(str(fingerprint))
    if battle_tag:
        keys.append(str(battle_tag))
    return tuple(dict.fromkeys(str(key) for key in keys if str(key).strip()))


def resolve_event_snapshot(
    event: Mapping[str, Any],
    snapshot_index: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve an inline or indexed snapshot for one queued event.

    None means no raw snapshot was supplied. The function never treats a model
    packet, token tensor, or queue row as a simulator state.
    """

    base_dir = Path(str((snapshot_index or {}).get("__base_dir") or ".")).resolve()
    inline = None
    for field in ("snapshot", "raw_snapshot", "snapshot_path"):
        if field in event and event.get(field) is not None:
            inline = event.get(field)
            break
    source_metadata = None
    reference = None
    matched_key = None
    if inline is not None:
        value = _load_snapshot_value(inline, base_dir=base_dir)
        state, source_metadata, reference = _unwrap_snapshot(value)
    else:
        if not snapshot_index:
            return None
        for key in _event_snapshot_keys(event):
            if key in snapshot_index:
                matched_key = key
                value = _load_snapshot_value(snapshot_index[key], base_dir=base_dir)
                state, source_metadata, reference = _unwrap_snapshot(value)
                break
        else:
            return None
    if not isinstance(state, Mapping):
        raise ValueError(f"snapshot for {override_event_id(event)} is not an object")
    return {
        "snapshot": dict(state),
        "source": dict(source_metadata) if isinstance(source_metadata, Mapping) else None,
        "reference": reference or matched_key,
    }


def event_agent_side(event: Mapping[str, Any], source_metadata: Mapping[str, Any] | None = None) -> str:
    """Resolve learner side from explicit metadata or canary orientation."""

    source = event.get("source")
    source = source if isinstance(source, Mapping) else {}
    metadata = source_metadata if isinstance(source_metadata, Mapping) else {}
    for value in (metadata.get("agent_side"), source.get("agent_side"), event.get("agent_side")):
        if str(value) in {"p1", "p2"}:
            return str(value)
    orientation = str(source.get("orientation") or event.get("orientation") or "")
    if orientation in {"p1", "p2"}:
        return orientation
    if orientation == "candidate_challenges":
        return "p1"
    if orientation == "opponent_challenges":
        return "p2"
    raise ValueError(f"cannot infer agent side for override event {override_event_id(event)}")


def _event_pair(event: Mapping[str, Any], name: str) -> tuple[int, int] | None:
    value = event.get(name)
    if isinstance(value, Mapping):
        value = (
            value.get("slot0", value.get("action0")),
            value.get("slot1", value.get("action1")),
        )
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if value[0] is None or value[1] is None:
        return None
    return int(value[0]), int(value[1])


def event_candidate(event: Mapping[str, Any], name: str) -> CounterfactualCandidate | None:
    """Extract one canonical/action-string pair from a queue event."""

    pair = _event_pair(event, name)
    choice = normalize_showdown_choice(event.get(f"{name}_showdown_choice"))
    if choice is None:
        choice = normalize_showdown_choice(event.get(f"{name}_choice"))
    if pair is None:
        return None
    if choice is None:
        for row in event.get("candidates") or ():
            if not isinstance(row, Mapping):
                continue
            row_pair_raw = (
                row.get("action0", row.get("slot0")),
                row.get("action1", row.get("slot1")),
            )
            try:
                row_pair = (int(row_pair_raw[0]), int(row_pair_raw[1]))
            except (TypeError, ValueError):
                row_pair = None
            if row_pair == pair:
                choice = normalize_showdown_choice(row.get("showdown_choice") or row.get("choice"))
                if choice:
                    break
    if choice is None:
        return None
    return CounterfactualCandidate(pair[0], pair[1], choice)


def build_event_source(
    event: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    source_metadata: Mapping[str, Any] | None,
    *,
    source_state_hash: str,
) -> CounterfactualSource:
    """Combine snapshot metadata with queue provenance into one source row."""

    event_source = event.get("source")
    event_source = event_source if isinstance(event_source, Mapping) else {}
    metadata = dict(source_metadata or {})
    agent_side = event_agent_side(event, metadata)
    if metadata.get("source_state_hash") and str(metadata["source_state_hash"]) != str(source_state_hash):
        raise ValueError(
            "snapshot source_state_hash does not match restored simulator state: "
            f"{metadata['source_state_hash']} != {source_state_hash}"
        )
    team_provenance = metadata.get("team_provenance")
    if not isinstance(team_provenance, Mapping):
        team_provenance = {
            "agent_side": agent_side,
            "opponent_side": "p2" if agent_side == "p1" else "p1",
            "learner_team_id": event_source.get("learner_team_id"),
            "learner_family_id": event_source.get("learner_family_id"),
            "opponent_team_id": event_source.get("opponent_team_id"),
            "opponent_family_id": event_source.get("opponent_family_id"),
            "orientation_pair_id": event_source.get("orientation_pair_id"),
            "rollout_seed": event_source.get("rollout_seed"),
        }
    schedule_assignment = metadata.get("schedule_assignment")
    if not isinstance(schedule_assignment, Mapping):
        schedule_assignment = None
    coverage = metadata.get("coverage_strata") or ()
    if isinstance(coverage, str):
        coverage = (coverage,)
    return CounterfactualSource(
        source_state_hash=str(source_state_hash),
        agent_side=agent_side,
        battle_id=metadata.get("battle_id") or event_source.get("battle_tag"),
        trajectory_id=metadata.get("trajectory_id") or event_source.get("battle_tag"),
        source_state_id=metadata.get("source_state_id") or override_event_id(event),
        tokens=metadata.get("tokens"),
        mask_slot0=metadata.get("mask_slot0"),
        mask_slot1=metadata.get("mask_slot1"),
        roster_species=tuple(metadata.get("roster_species") or ()),
        request_type=metadata.get("request_type"),
        force_switch=metadata.get("force_switch"),
        snapshot=dict(snapshot),
        feature_contract=(
            metadata.get("feature_contract")
            if isinstance(metadata.get("feature_contract"), Mapping)
            else None
        ),
        feature_contract_sha256=metadata.get("feature_contract_sha256"),
        typed_vocab_sha256=metadata.get("typed_vocab_sha256"),
        team_provenance=dict(team_provenance),
        schedule_assignment=dict(schedule_assignment) if schedule_assignment is not None else None,
        coverage_strata=tuple(coverage),
    )


def source_observation_complete(source: CounterfactualSource) -> bool:
    """Whether a raw snapshot is accompanied by model-facing provenance."""

    return bool(
        source.tokens is not None
        and source.mask_slot0 is not None
        and source.mask_slot1 is not None
        and source.roster_species
        and source.request_type
        and source.feature_contract_sha256
    )


def _fixed_policy(choice: str) -> Callable[[Mapping[str, Any]], str]:
    normalized = normalize_showdown_choice(choice)
    if not normalized:
        raise ValueError("fixed continuation choice must be non-empty")
    return lambda _request: normalized


def collect_override_forks(
    events: Sequence[Mapping[str, Any]],
    snapshot_index: Mapping[str, Any] | None,
    *,
    simulator_root: Path,
    pin: SimulatorPin,
    horizon: int,
    future_seeds: Sequence[Any],
    opponent_policy: str = "native_max_damage",
    opponent_choice: str = "move 1 +1, move 1 +1",
    agent_policy: str = "native_max_damage",
    agent_choice: str = "move 1 +1, move 1 +1",
    opponent_policy_id: str | None = None,
    opponent_checkpoint: str | None = None,
    agent_policy_id: str | None = None,
    agent_checkpoint: str | None = None,
    wall_clock_cap_s: float | None = None,
    bridge_factory: Callable[..., ShowdownBattleBridge] | None = None,
) -> tuple[list[ForkSample], dict[str, Any], list[dict[str, Any]], list[CounterfactualSource]]:
    """Replay queued baseline/selected actions when raw snapshots are present.

    Failures are isolated per event and returned in event_results so a single
    stale or illegal queue row does not discard otherwise valid forks.
    common_seed_fork_ready is true only when every queued event completed.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    seeds = list(future_seeds)
    if not seeds:
        raise ValueError("future_seeds must contain at least one seed")
    if opponent_policy not in {"native_max_damage", "fixed"}:
        raise ValueError("opponent_policy must be native_max_damage or fixed")
    if agent_policy not in {"native_max_damage", "fixed"}:
        raise ValueError("agent_policy must be native_max_damage or fixed")
    simulator_root = Path(simulator_root).resolve()
    provenance = verify_simulator_pin(simulator_root, pin)
    bridge_factory = bridge_factory or ShowdownBattleBridge
    samples: list[ForkSample] = []
    sources: list[CounterfactualSource] = []
    event_results: list[dict[str, Any]] = []

    with bridge_factory(simulator_root=simulator_root) as bridge:
        backend = ShowdownForkBackend(bridge)
        collector = StateForkCollector(
            backend,
            simulator_commit=provenance["commit"],
            simulator_dist_sha256=provenance.get("dist_sha256"),
        )
        for event in events:
            event_id = override_event_id(event)
            result: dict[str, Any] = {
                "event_id": event_id,
                "status": "pending",
                "snapshot_reference": None,
                "source_state_hash": None,
                "samples": 0,
                "observation_complete": False,
            }
            try:
                resolved = resolve_event_snapshot(event, snapshot_index)
                if resolved is None:
                    result["reason"] = "requires_showdown_toJSON_snapshot"
                    event_results.append(result)
                    continue
                result["snapshot_reference"] = resolved.get("reference")
                state = resolved["snapshot"]
                bridge.restore(state)
                restored = bridge.snapshot()
                state_hash = str(restored["state_hash"])
                result["source_state_hash"] = state_hash
                parity = bridge.roundtrip()
                result["clone_parity"] = bool(parity.get("equal"))
                if not parity.get("equal"):
                    raise ValueError(
                        "snapshot round-trip mismatch: "
                        f"{parity.get('before_hash')} != {parity.get('after_hash')}"
                    )
                source = build_event_source(
                    event,
                    restored["state"],
                    resolved.get("source"),
                    source_state_hash=state_hash,
                )
                baseline = event_candidate(event, "baseline")
                selected = event_candidate(event, "selected")
                if baseline is None or selected is None:
                    raise ValueError("queue row lacks canonical baseline/selected choice records")
                if baseline.action_pair == selected.action_pair and baseline.choice == selected.choice:
                    raise ValueError("queue row does not contain a changed action")
                agent_side = source.agent_side
                opponent_side = "p2" if agent_side == "p1" else "p1"

                if opponent_policy == "native_max_damage":
                    opponent_callback = lambda _request, side=opponent_side: normalize_showdown_choice(
                        bridge.max_damage_choice(side).get("choice")
                    )
                else:
                    opponent_callback = _fixed_policy(opponent_choice)
                if agent_policy == "native_max_damage":
                    agent_callback = lambda _request, side=agent_side: normalize_showdown_choice(
                        bridge.max_damage_choice(side).get("choice")
                    )
                else:
                    agent_callback = _fixed_policy(agent_choice)

                rows = collector.collect(
                    [baseline, selected],
                    agent_side=agent_side,
                    opponent_policy_id=opponent_policy_id or opponent_policy,
                    opponent_checkpoint=opponent_checkpoint,
                    opponent_policy=opponent_callback,
                    agent_policy=agent_callback,
                    horizon=horizon,
                    requested_horizon=horizon,
                    prng_seeds=seeds,
                    source=source,
                    source_state_id=source.source_state_id,
                    strict_candidates=True,
                    wall_clock_cap_s=wall_clock_cap_s,
                    agent_policy_id=agent_policy_id or agent_policy,
                    agent_checkpoint=agent_checkpoint,
                    policy_context={
                        "causal_overlay": "baseline_vs_selected",
                        "opponent_policy": opponent_policy,
                        "agent_continuation_policy": agent_policy,
                        "future_seeds": list(seeds),
                    },
                )
                samples.extend(rows)
                sources.append(source)
                result.update(
                    {
                        "status": "completed",
                        "samples": len(rows),
                        "candidate_count": 2,
                        "observation_complete": source_observation_complete(source),
                    }
                )
            except Exception as exc:  # isolate stale queue rows and continue
                result.update(
                    {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            event_results.append(result)

    counts = Counter(str(row.get("status")) for row in event_results)
    all_completed = bool(event_results) and counts.get("completed", 0) == len(event_results)
    report = {
        "schema_version": 1,
        "artifact_kind": "marginal_override_common_seed_forks",
        "status": "completed" if all_completed else "partial" if samples else "pending",
        "common_seed_fork_ready": all_completed,
        "events_requested": len(events),
        "events_completed": counts.get("completed", 0),
        "events_pending": counts.get("pending", 0),
        "events_failed": counts.get("failed", 0),
        "samples_written": len(samples),
        "candidate_pairs": 2 * counts.get("completed", 0),
        "horizon": int(horizon),
        "future_seeds": list(seeds),
        "opponent_policy": opponent_policy,
        "agent_continuation_policy": agent_policy,
        "simulator": provenance,
        "source_observation_complete": sum(
            bool(row.get("observation_complete")) for row in event_results
        ),
        "event_status_counts": dict(sorted(counts.items())),
        "event_results": event_results,
    }
    return samples, report, event_results, sources


def write_override_fork_outputs(
    samples: Iterable[ForkSample],
    sources: Iterable[CounterfactualSource],
    *,
    out_path: Path,
    report: Mapping[str, Any],
    event_results_path: Path | None = None,
    sources_path: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, str]:
    """Write forks, de-duplicated raw source snapshots, event statuses, report."""

    out_path = Path(out_path).resolve()
    count = write_jsonl(out_path, samples)
    paths: dict[str, str] = {"forks": str(out_path)}
    if sources_path is None:
        sources_path = out_path.with_name("sources.jsonl")
    unique: dict[str, CounterfactualSource] = {}
    for source in sources:
        unique.setdefault(source.source_state_hash, source)
    write_jsonl(sources_path.resolve(), (source.to_dict() for source in unique.values()))
    paths["sources"] = str(sources_path.resolve())
    if event_results_path is not None:
        event_results_path = event_results_path.resolve()
        event_results_path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(report.get("event_results") or [])
        with event_results_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths["event_results"] = str(event_results_path)
    if report_path is None:
        report_path = out_path.with_name("override_forks_report.json")
    report_path = report_path.resolve()
    report_payload = dict(report)
    report_payload["samples_written"] = int(count)
    report_payload["forks_path"] = str(out_path)
    report_payload["sources_path"] = str(sources_path.resolve())
    if event_results_path is not None:
        report_payload["event_results_path"] = str(event_results_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
    paths["report"] = str(report_path)
    return paths
