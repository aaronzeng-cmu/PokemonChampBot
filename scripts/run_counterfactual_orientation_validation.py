#!/usr/bin/env python3
"""Collect a fresh, matched-orientation validation artifact.

This is deliberately separate from the sealed holdout and from the older
fixed-matchup pilots.  It materializes scheduler-bound p1/p2 pairs from the
Regulation MC validation corpus, runs the ordinary general-team pilot for each
assignment, and records a precision-based stopping trace.  The stop rule is
based on bootstrap uncertainty over true ``orientation_pair_id`` units; it
never treats individual fork rows as independent orientation pairs.

The default command is a dry run.  ``--execute`` is required to launch the
Showdown-backed pilots.  ``split=holdout`` is intentionally unsupported.
Executed runs copy the terminal pilot rows into a versioned dense-v2
``sources.jsonl``/``transitions.jsonl`` artifact and, when the frozen V3a
checkpoints are available, build the equal-weight hidden-policy ensemble.
The old terminal-return precision trace is retained for diagnostics; the
authoritative stopping statistic is the pair-weighted hidden-policy regret
delta against V3a.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_counterfactual_general_team import (  # noqa: E402
    _augment_rows,
    _read_jsonl,
    _run_pilot,
    _summary,
    _write_jsonl,
)
from scripts.summarize_dense_dynamics_ensemble import build_report as build_dense_ensemble_report  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.team_scheduler import (  # noqa: E402
    load_team_schedule,
    materialize_team_schedule,
    save_team_schedule,
)
from src.doubles.teams.team_corpus import load_team_corpus  # noqa: E402
from config.settings import AUTHORITATIVE_REGULATION  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _skip_json_value(text: str, start: int) -> int:
    """Return the offset immediately after one JSON value.

    This is a small lexical scanner, not a second JSON implementation: it is
    only used to skip the repeated ``source``/provenance objects before the
    remaining fork metadata is decoded.  Quoted strings and escaped quotes
    are handled so nested braces in snapshots cannot terminate the scan.
    """

    length = len(text)
    if start >= length:
        raise ValueError("truncated JSON value")
    first = text[start]
    if first == '"':
        escaped = False
        for index in range(start + 1, length):
            char = text[index]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                return index + 1
        raise ValueError("unterminated JSON string")
    if first not in "[{":
        index = start
        while index < length and text[index] not in ",}]\t\r\n ":
            index += 1
        return index
    opening, closing = ("[", "]") if first == "[" else ("{", "}")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, length):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError("unterminated JSON container")


def _loads_json_object_skipping(line: str, drop_fields: set[str]) -> dict[str, Any]:
    """Decode one object while lexically skipping selected top-level fields."""

    decoder = json.JSONDecoder()
    text = line.strip()
    if not text.startswith("{"):
        raise ValueError("JSONL row must be an object")
    index = 1
    length = len(text)
    result: dict[str, Any] = {}
    while True:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            raise ValueError("truncated JSON object")
        if text[index] == "}":
            return result
        key, index = decoder.raw_decode(text, index)
        if not isinstance(key, str):
            raise ValueError("JSON object key must be a string")
        while index < length and text[index].isspace():
            index += 1
        if index >= length or text[index] != ":":
            raise ValueError("JSON object key is missing a colon")
        index += 1
        while index < length and text[index].isspace():
            index += 1
        if key in drop_fields:
            index = _skip_json_value(text, index)
        else:
            value, index = decoder.raw_decode(text, index)
            result[key] = value
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            raise ValueError("truncated JSON object")
        if text[index] == ",":
            index += 1
            continue
        if text[index] == "}":
            return result
        raise ValueError("JSON object has an invalid separator")


def _iter_jsonl_objects(path: Path, *, drop_fields: set[str] | None = None):
    """Yield JSON objects from a JSONL artifact without retaining the file.

    Orientation pilots duplicate the self-contained source snapshot on every
    fork row.  The resulting JSONL is intentionally easy to replay, but can
    be several gigabytes even for a modest number of rows.  Post-processing
    should therefore stream it whenever it only needs row metadata.
    """

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = _loads_json_object_skipping(line, drop_fields or set())
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain an object")
            yield value


def _read_jsonl_compact(path: Path) -> list[dict[str, Any]]:
    """Read fork metadata while dropping the repeated nested source packet.

    The source packet is required by the simulator collectors, so the on-disk
    artifact is never modified.  The orientation summary only needs the fork
    fields themselves and receives source metadata from ``sources.jsonl``;
    omitting ``source`` here keeps a resumed post-processing run bounded in
    memory even when the input contains many repeated snapshots.
    """

    rows: list[dict[str, Any]] = []
    # These fields are duplicated on every fork row and are not needed by
    # orientation metrics.  Skipping them lexically avoids constructing the
    # multi-gigabyte nested source snapshots during a resumed run.
    drop_fields = {"source", "policy_context", "team_provenance", "schedule_assignment"}
    for value in _iter_jsonl_objects(path, drop_fields=drop_fields):
        rows.append(value)
    return rows


def _count_unresolved_target_rows(path: Path, target_policy_id: str) -> int:
    """Count unresolved rows for one policy without loading a large artifact."""

    count = 0
    for row in _iter_jsonl_objects(
        path,
        drop_fields={"source", "policy_context", "team_provenance", "schedule_assignment", "action", "candidate"},
    ):
        if str(row.get("opponent_policy_id") or "") != str(target_policy_id):
            continue
        if bool(row.get("censored")) or not bool(row.get("terminal")) or row.get("return_value") is None:
            count += 1
    return count


def _source_pair_id(source: Mapping[str, Any]) -> str | None:
    provenance = source.get("team_provenance") or {}
    assignment = source.get("schedule_assignment") or {}
    value = provenance.get("orientation_pair_id") or assignment.get("orientation_pair_id")
    return str(value) if value else None


def _share_pair_rollout_seeds(schedule: Mapping[str, Any]) -> dict[str, Any]:
    """Return a schedule whose two orientation members use the same seed."""

    payload = json.loads(json.dumps(dict(schedule), ensure_ascii=False))
    assignments = list(payload.get("assignments") or [])
    for index in range(0, len(assignments) - 1, 2):
        first, second = assignments[index], assignments[index + 1]
        if first.get("orientation_pair_id") != second.get("orientation_pair_id"):
            raise ValueError("matched orientation schedule has a broken pair boundary")
        second["rollout_seed"] = first.get("rollout_seed")
    payload.pop("sha256", None)
    from src.doubles.rl.team_scheduler import schedule_digest

    payload["sha256"] = schedule_digest(payload)
    return payload


def _trim_orientation_schedule(schedule: Mapping[str, Any], pairs: int) -> dict[str, Any]:
    """Reuse the first ``pairs`` matched pairs from a prepared schedule.

    The source schedule is validated before trimming.  Recomputing the digest
    on the bounded prefix keeps the copied schedule independently replayable
    while retaining the original hash in the caller's metadata.
    """

    if int(pairs) <= 0:
        raise ValueError("pairs must be positive")
    payload = json.loads(json.dumps(dict(schedule), ensure_ascii=False))
    assignments = list(payload.get("assignments") or [])
    required = int(pairs) * 2
    if len(assignments) < required:
        raise ValueError(
            f"prepared orientation schedule has {len(assignments) // 2} pairs; "
            f"{pairs} requested"
        )
    assignments = assignments[:required]
    payload["assignments"] = assignments
    payload["battles"] = required
    # Rebuild exposure summaries from the retained assignment prefix.  These
    # fields are diagnostic; the assignment rows and digest are authoritative.
    family_counts: dict[str, dict[str, int]] = {
        "learner": defaultdict(int),
        "opponent": defaultdict(int),
    }
    team_counts: dict[str, dict[str, int]] = {
        "learner": defaultdict(int),
        "opponent": defaultdict(int),
    }
    orientation_counts: dict[str, int] = defaultdict(int)
    learner_family_orientation_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for assignment in assignments:
        learner = assignment.get("learner") or {}
        opponent = assignment.get("opponent") or {}
        orientation = str(assignment.get("orientation") or "")
        for role, record in (("learner", learner), ("opponent", opponent)):
            family_counts[role][str(record.get("family_id") or "")] += 1
            team_counts[role][str(record.get("team_id") or "")] += 1
        orientation_counts[orientation] += 1
        family = str(learner.get("family_id") or "")
        if family and orientation:
            learner_family_orientation_counts[family][orientation] += 1
    payload["family_counts"] = {
        role: dict(sorted(counts.items())) for role, counts in sorted(family_counts.items())
    }
    payload["team_counts"] = {
        role: dict(sorted(counts.items())) for role, counts in sorted(team_counts.items())
    }
    payload["orientation_counts"] = dict(sorted(orientation_counts.items()))
    pool_families = [str(value) for value in (payload.get("family_pool_ids") or [])]
    payload["learner_family_orientation_counts"] = {
        family: {
            "candidate_challenges": int(learner_family_orientation_counts[family]["candidate_challenges"]),
            "opponent_challenges": int(learner_family_orientation_counts[family]["opponent_challenges"]),
        }
        for family in (pool_families or sorted(learner_family_orientation_counts))
    }
    payload.pop("sha256", None)
    from src.doubles.rl.team_scheduler import schedule_digest

    payload["sha256"] = schedule_digest(payload)
    return payload


def _is_terminal_row(row: Mapping[str, Any]) -> bool:
    return bool(row.get("terminal")) and not bool(row.get("censored")) and row.get("return_value") is not None


def _censoring_by_side_and_opponent_policy(
    sources: Sequence[Mapping[str, Any]],
    forks: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Report censoring separately for each orientation and continuation."""

    source_by_hash = {str(row.get("source_state_hash") or ""): row for row in sources}
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row in forks:
        source = source_by_hash.get(str(row.get("source_state_hash") or "")) or {}
        side = str(source.get("agent_side") or "unknown")
        policy = str(row.get("opponent_policy_id") or "unknown")
        censored = int(
            bool(row.get("censored"))
            or not bool(row.get("terminal"))
            or row.get("return_value") is None
        )
        buckets[(side, policy)].append(censored)
    result: dict[str, dict[str, dict[str, float | int]]] = defaultdict(dict)
    for (side, policy), values in sorted(buckets.items()):
        result[side][policy] = {
            "rows": len(values),
            "censored": int(sum(values)),
            "censor_rate": float(sum(values) / len(values)) if values else 0.0,
        }
    return {side: dict(policies) for side, policies in sorted(result.items())}


_SLICE_ALIASES: dict[str, frozenset[str]] = {
    "ordinary": frozenset({"ordinary", "stratum:ordinary", "request:ordinary"}),
    "forced_switch": frozenset(
        {
            "forced_switch",
            "stratum:forced_switch",
            "stratum:single_forced_switch",
            "stratum:double_forced_switch",
            "request:forced_switch",
        }
    ),
    "one_side_endgame": frozenset({"one_side_endgame", "stratum:one_side_endgame"}),
    "mutual_endgame": frozenset({"mutual_endgame", "stratum:mutual_endgame"}),
    "late": frozenset({"late", "stratum:phase_late", "phase:late"}),
    "tie_sensitive": frozenset({"tie_sensitive", "stratum:speed_order_sensitive"}),
    "non_tie": frozenset({"non_tie"}),
}


# The fixed ensemble is intentionally explicit.  A caller can override this
# list for a different frozen ensemble, but the default points at the three
# V3a-frozen seeds used by the last validated dense-dynamics screen.  Keeping
# the paths here makes the orientation artifact self-describing and prevents
# an evaluation run from silently selecting a retrospectively best seed.
_DEFAULT_ENSEMBLE_CHECKPOINTS: tuple[Path, ...] = (
    Path("models/experiments/dense_dynamics_medium_v6_common_seeds/v3a_frozen_seed0/dense_dynamics_frozen_seed0.pt"),
    Path("models/experiments/dense_dynamics_medium_v6_common_seeds/v3a_frozen_seed1/dense_dynamics_frozen_seed1.pt"),
    Path("models/experiments/dense_dynamics_medium_v6_common_seeds/v3a_frozen_seed2/dense_dynamics_frozen_seed2.pt"),
)


def _source_has_slice(source: Mapping[str, Any], slice_name: str) -> bool:
    labels = {str(value) for value in (source.get("coverage_strata") or ())}
    labels.update(str(value) for value in (source.get("selection_features") or ()))
    if slice_name == "non_tie":
        return "stratum:speed_order_sensitive" not in labels and "tie_sensitive" not in labels
    aliases = _SLICE_ALIASES.get(slice_name, frozenset({slice_name}))
    return bool(labels & aliases)


def _bootstrap_ci(values: Sequence[float], *, seed: int, draws: int = 4000) -> list[float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 1:
        value = float(array[0])
        return [value, value]
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(draws, len(array)), replace=True).mean(axis=1)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def _bootstrap_interval(values: Sequence[float], *, seed: int, draws: int) -> dict[str, float | None]:
    """Return a reproducible percentile interval for pair-level values."""

    ci = _bootstrap_ci(values, seed=seed, draws=draws)
    return {
        "lower": float(ci[0]) if ci is not None else None,
        "upper": float(ci[1]) if ci is not None else None,
    }


def hidden_ensemble_precision(
    ensemble_report: Mapping[str, Any],
    *,
    bootstrap_seed: int,
    draws: int = 4000,
    required_slices: Sequence[str] = (),
    min_slice_pairs: int = 0,
) -> dict[str, Any]:
    """Measure fixed-ensemble precision against V3a on hidden-policy rows.

    The terminal fork statistic used by the original orientation runner is
    candidate-weighted and can change when one side contributes more rows.
    This estimator instead consumes the *fixed ensemble* hidden-policy-
    weighted details produced by ``summarize_dense_dynamics_ensemble``.  It
    first averages cells within each source state, then gives each source
    equal weight within an orientation pair, and finally gives each matched
    pair equal weight in the confidence interval.  Negative
    ``model_minus_v3a`` values favour the dynamics model.
    """

    hidden = ensemble_report.get("hidden_opponent") or {}
    modes = hidden.get("modes") if isinstance(hidden, Mapping) else None
    policy_weighted = modes.get("policy_weighted") if isinstance(modes, Mapping) else None
    details = policy_weighted.get("details") if isinstance(policy_weighted, Mapping) else None
    if not isinstance(details, list):
        details = []

    # pair -> side -> source -> rows.  Source-level averaging prevents a
    # source with many held-out policy/seed cells from dominating its pair.
    grouped: dict[str, dict[str, dict[str, list[tuple[float, float, Mapping[str, Any]]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in details:
        if not isinstance(row, Mapping):
            continue
        pair = str(row.get("orientation_pair_id") or "")
        side = str(row.get("orientation") or "")
        source = str(row.get("source_state_hash") or "")
        if not pair or side not in {"p1", "p2"} or not source:
            continue
        try:
            model_regret = float(row["regret"])
            v3a_regret = float(row["v3a_regret"])
        except (KeyError, TypeError, ValueError):
            # A V3a comparator is required for the precision rule; rows that
            # cannot be paired are retained in the diagnostic counts below.
            continue
        grouped[pair][side][source].append((model_regret, v3a_regret, row))

    pair_rows: list[dict[str, Any]] = []
    for pair, by_side in sorted(grouped.items()):
        side_rows: dict[str, dict[str, Any]] = {}
        for side in ("p1", "p2"):
            by_source = by_side.get(side, {})
            source_rows: list[dict[str, Any]] = []
            for source, values in sorted(by_source.items()):
                model = float(np.mean([value[0] for value in values]))
                v3a = float(np.mean([value[1] for value in values]))
                labels = [value[2] for value in values]
                slice_labels = set()
                for label in labels:
                    request = str(label.get("request_type") or "")
                    if bool(label.get("forced_switch")) or request.casefold() == "switch":
                        slice_labels.add("forced_switch")
                    else:
                        slice_labels.add("ordinary")
                    phase = str(label.get("phase") or "")
                    if phase:
                        slice_labels.add(phase)
                    if bool(label.get("one_side_endgame", label.get("endgame"))):
                        slice_labels.update({"one_side_endgame", "endgame"})
                    if bool(label.get("mutual_endgame", label.get("endgame"))):
                        slice_labels.add("mutual_endgame")
                    if bool(label.get("tie_sensitive")) or "tie_sensitive" in (label.get("slices") or ()):
                        slice_labels.add("tie_sensitive")
                    else:
                        slice_labels.add("non_tie")
                source_rows.append(
                    {
                        "source_state_hash": source,
                        "model_regret": model,
                        "v3a_regret": v3a,
                        "model_minus_v3a": model - v3a,
                        "cells": len(values),
                        "slices": sorted(slice_labels),
                    }
                )
            if source_rows:
                side_rows[side] = {
                    "sources": len(source_rows),
                    "model_regret": float(np.mean([row["model_regret"] for row in source_rows])),
                    "v3a_regret": float(np.mean([row["v3a_regret"] for row in source_rows])),
                    "model_minus_v3a": float(np.mean([row["model_minus_v3a"] for row in source_rows])),
                    "source_rows": source_rows,
                }
        if "p1" not in side_rows or "p2" not in side_rows:
            continue
        p1 = side_rows["p1"]
        p2 = side_rows["p2"]
        pair_rows.append(
            {
                "orientation_pair_id": pair,
                "p1": p1,
                "p2": p2,
                "model_regret": float(np.mean([p1["model_regret"], p2["model_regret"]])),
                "v3a_regret": float(np.mean([p1["v3a_regret"], p2["v3a_regret"]])),
                "model_minus_v3a": float(np.mean([p1["model_minus_v3a"], p2["model_minus_v3a"]])),
                "p2_minus_p1_model_regret": float(p2["model_regret"] - p1["model_regret"]),
                "p2_minus_p1_delta_vs_v3a": float(p2["model_minus_v3a"] - p1["model_minus_v3a"]),
            }
        )

    def _side_summary(side: str) -> dict[str, Any]:
        values = [row[side]["model_minus_v3a"] for row in pair_rows]
        model = [row[side]["model_regret"] for row in pair_rows]
        v3a = [row[side]["v3a_regret"] for row in pair_rows]
        return {
            "pairs": len(values),
            "model_regret": float(np.mean(model)) if model else None,
            "v3a_regret": float(np.mean(v3a)) if v3a else None,
            "model_minus_v3a": float(np.mean(values)) if values else None,
            "model_minus_v3a_ci95": _bootstrap_interval(values, seed=bootstrap_seed + (1 if side == "p1" else 2), draws=draws),
        }

    deltas = [float(row["model_minus_v3a"]) for row in pair_rows]
    delta_ci = _bootstrap_interval(deltas, seed=bootstrap_seed, draws=draws)
    orientation_deltas = [float(row["p2_minus_p1_delta_vs_v3a"]) for row in pair_rows]
    model_orientation = [float(row["p2_minus_p1_model_regret"]) for row in pair_rows]
    slice_counts: dict[str, dict[str, int]] = {
        name: {"p1": 0, "p2": 0, "pair_any_side": 0, "pair_both_sides": 0}
        for name in required_slices
    }
    for name in required_slices:
        for row in pair_rows:
            has_side = {}
            for side in ("p1", "p2"):
                # A side can contribute both tie-sensitive and non-tie
                # sources within one orientation pair.  Test each source
                # independently; collapsing all labels for the side makes
                # ``non_tie`` disappear whenever that side has even one
                # speed-sensitive source.
                has_side[side] = any(
                    _source_has_slice(
                        {"coverage_strata": set(source.get("slices") or ())},
                        name,
                    )
                    for source in row[side]["source_rows"]
                )
                slice_counts[name][side] += int(has_side[side])
            slice_counts[name]["pair_any_side"] += int(has_side.get("p1", False) or has_side.get("p2", False))
            slice_counts[name]["pair_both_sides"] += int(
                has_side.get("p1", False) and has_side.get("p2", False)
            )
    slice_gate = {
        name: {
            "p1": counts["p1"] >= min_slice_pairs,
            "p2": counts["p2"] >= min_slice_pairs,
            "pass": counts["p1"] >= min_slice_pairs and counts["p2"] >= min_slice_pairs,
        }
        for name, counts in slice_counts.items()
    }
    return {
        "metric": "fixed_ensemble_hidden_policy_weighted_regret_delta_vs_v3a",
        "aggregation": "equal-weight source states within side, equal-weight p1/p2 sides within orientation pair",
        "candidate_surface": "fixed ensemble common legal candidate intersection",
        "pairs": len(pair_rows),
        "pair_rows": pair_rows,
        "model_minus_v3a": float(np.mean(deltas)) if deltas else None,
        "model_minus_v3a_ci95": delta_ci,
        "model_minus_v3a_half_width": (
            float((delta_ci["upper"] - delta_ci["lower"]) / 2.0)
            if len(deltas) > 1 else (0.0 if deltas else None)
        ),
        "p1": _side_summary("p1"),
        "p2": _side_summary("p2"),
        "p2_minus_p1_model_regret": float(np.mean(model_orientation)) if model_orientation else None,
        "p2_minus_p1_model_regret_ci95": _bootstrap_interval(model_orientation, seed=bootstrap_seed + 3, draws=draws),
        "p2_minus_p1_delta_vs_v3a": float(np.mean(orientation_deltas)) if orientation_deltas else None,
        "p2_minus_p1_delta_vs_v3a_ci95": _bootstrap_interval(orientation_deltas, seed=bootstrap_seed + 4, draws=draws),
        "slice_counts": slice_counts,
        "slice_gate": slice_gate,
        "required_slices": list(required_slices),
        "min_slice_pairs": int(min_slice_pairs),
        "missing_v3a_comparator_rows": sum(
            1
            for row in details
            if isinstance(row, Mapping)
            and row.get("orientation_pair_id")
            and row.get("v3a_regret") is None
        ),
    }


def ensemble_precision_stop(
    precision: Mapping[str, Any],
    *,
    completed_pairs: int,
    min_pairs: int,
    precision_half_width: float,
    censoring_by_side_and_policy: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    max_censor_rate: float | None = None,
) -> dict[str, Any]:
    """Apply the dense hidden-policy precision rule.

    This is deliberately separate from :func:`precision_stop`, which is kept
    as a backwards-compatible terminal-return diagnostic for old artifacts.
    """

    interval = precision.get("model_minus_v3a_ci95") or {}

    def _half_width(value: Mapping[str, Any] | None) -> float | None:
        value = value or {}
        lower = value.get("lower")
        upper = value.get("upper")
        return (
            float(upper - lower) / 2.0
            if lower is not None and upper is not None
            else None
        )

    width = _half_width(interval)
    p2_precision = precision.get("p2") or {}
    p2_interval = p2_precision.get("model_minus_v3a_ci95") or {}
    p2_width = _half_width(p2_interval)
    did_interval = precision.get("p2_minus_p1_delta_vs_v3a_ci95") or {}
    did_width = _half_width(did_interval)
    slice_gate = precision.get("slice_gate") or {}
    slices_ready = all(bool(value.get("pass")) for value in slice_gate.values())
    censoring = censoring_by_side_and_policy or {}
    censor_cells = [
        (str(side), str(policy), value)
        for side, policies in censoring.items()
        if isinstance(policies, Mapping)
        for policy, value in policies.items()
        if isinstance(value, Mapping)
    ]
    censoring_ready = True
    if max_censor_rate is not None:
        # A production gate needs both orientations and every observed
        # continuation policy on both sides.  Treating an absent side/policy
        # cell as passing would let candidate-count imbalance hide censoring.
        sides = {side for side, _policy, _value in censor_cells}
        policies = {policy for _side, policy, _value in censor_cells}
        censoring_ready = (
            sides == {"p1", "p2"}
            and bool(policies)
            and all(
                isinstance(censoring.get(side), Mapping)
                and isinstance(censoring[side].get(policy), Mapping)
                and censoring[side][policy].get("rows", 0) > 0
                and censoring[side][policy].get("censor_rate") is not None
                and float(censoring[side][policy]["censor_rate"]) <= float(max_censor_rate)
                for side in ("p1", "p2")
                for policy in policies
            )
        )
    checks = {
        "minimum_pair_count": int(completed_pairs) >= int(min_pairs),
        "ensemble_regret_delta_ci_half_width": width is not None and width <= float(precision_half_width),
        "p2_regret_delta_ci_half_width": p2_width is not None and p2_width <= float(precision_half_width),
        "orientation_difference_in_differences_ci_half_width": (
            did_width is not None and did_width <= float(precision_half_width)
        ),
        "required_slice_coverage": slices_ready,
        "censoring_by_side_and_opponent_policy": censoring_ready,
    }
    return {
        "stop": bool(all(checks.values())),
        "checks": checks,
        "completed_pairs": int(completed_pairs),
        "min_pairs": int(min_pairs),
        "precision_half_width_target": float(precision_half_width),
        "p2_regret_delta_half_width": p2_width,
        "orientation_difference_in_differences_half_width": did_width,
        "metric": "fixed_ensemble_hidden_policy_weighted_regret_delta_vs_v3a",
        "direction": "negative_delta_favors_fixed_ensemble",
        "max_censor_rate": max_censor_rate,
        "censoring_by_side_and_opponent_policy": censoring,
    }


def orientation_precision(
    sources: Sequence[Mapping[str, Any]],
    forks: Sequence[Mapping[str, Any]],
    *,
    bootstrap_seed: int,
    draws: int = 4000,
    required_slices: Sequence[str] = (),
    min_slice_pairs: int = 4,
) -> dict[str, Any]:
    """Return pair-level p2-minus-p1 precision and slice coverage."""

    source_by_hash = {str(row.get("source_state_hash")): row for row in sources}
    return_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in forks:
        source_hash = str(row.get("source_state_hash") or "")
        source = source_by_hash.get(source_hash)
        pair_id = _source_pair_id(source or {})
        if source is None or pair_id is None or not _is_terminal_row(row):
            continue
        side = str(source.get("agent_side") or "")
        if side in {"p1", "p2"}:
            return_values[(pair_id, side)].append(float(row["return_value"]))

    pair_rows: list[dict[str, Any]] = []
    pair_ids = sorted({pair_id for pair_id, _side in return_values})
    for pair_id in pair_ids:
        p1 = return_values.get((pair_id, "p1"), [])
        p2 = return_values.get((pair_id, "p2"), [])
        if not p1 or not p2:
            continue
        p1_mean = float(np.mean(p1))
        p2_mean = float(np.mean(p2))
        pair_rows.append(
            {
                "orientation_pair_id": pair_id,
                "p1_terminal_rows": len(p1),
                "p2_terminal_rows": len(p2),
                "p1_mean_return": p1_mean,
                "p2_mean_return": p2_mean,
                "p2_minus_p1": p2_mean - p1_mean,
            }
        )
    deltas = [float(row["p2_minus_p1"]) for row in pair_rows]
    ci = _bootstrap_ci(deltas, seed=bootstrap_seed, draws=draws)
    half_width = (float((ci[1] - ci[0]) / 2.0) if ci is not None else None)

    slice_counts: dict[str, dict[str, int]] = {
        name: {"p1": 0, "p2": 0, "pair_any_side": 0}
        for name in required_slices
    }
    sources_by_pair_side: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for source in sources:
        pair_id = _source_pair_id(source)
        side = str(source.get("agent_side") or "")
        if pair_id and side in {"p1", "p2"}:
            sources_by_pair_side[(pair_id, side)].append(source)
    for slice_name in required_slices:
        for pair_id in sorted({pair_id for pair_id, _side in sources_by_pair_side}):
            p1_has = any(_source_has_slice(source, slice_name) for source in sources_by_pair_side.get((pair_id, "p1"), []))
            p2_has = any(_source_has_slice(source, slice_name) for source in sources_by_pair_side.get((pair_id, "p2"), []))
            slice_counts[slice_name]["p1"] += int(p1_has)
            slice_counts[slice_name]["p2"] += int(p2_has)
            slice_counts[slice_name]["pair_any_side"] += int(p1_has or p2_has)
    slice_gate = {
        name: {
            "p1": counts["p1"] >= min_slice_pairs,
            "p2": counts["p2"] >= min_slice_pairs,
            "pass": counts["p1"] >= min_slice_pairs and counts["p2"] >= min_slice_pairs,
        }
        for name, counts in slice_counts.items()
    }
    return {
        "pair_count_with_both_terminal_sides": len(pair_rows),
        "pair_rows": pair_rows,
        "p2_minus_p1_mean": float(np.mean(deltas)) if deltas else None,
        "p2_minus_p1_ci": ci,
        "p2_minus_p1_half_width": half_width,
        "slice_counts": slice_counts,
        "slice_gate": slice_gate,
        "required_slices": list(required_slices),
        "min_slice_pairs": int(min_slice_pairs),
    }


def precision_stop(
    precision: Mapping[str, Any],
    *,
    completed_pairs: int,
    min_pairs: int,
    precision_half_width: float,
) -> dict[str, Any]:
    slice_gate = precision.get("slice_gate") or {}
    slices_ready = all(bool(value.get("pass")) for value in slice_gate.values())
    width = precision.get("p2_minus_p1_half_width")
    checks = {
        "minimum_pair_count": completed_pairs >= min_pairs,
        "orientation_ci_half_width": width is not None and float(width) <= precision_half_width,
        "required_slice_coverage": slices_ready,
    }
    return {
        "stop": bool(all(checks.values())),
        "checks": checks,
        "completed_pairs": int(completed_pairs),
        "min_pairs": int(min_pairs),
        "precision_half_width_target": float(precision_half_width),
    }


def _resolve_ensemble_checkpoints(values: Sequence[Path] | None) -> list[Path]:
    """Resolve an explicit or default frozen ensemble without best-seed selection."""

    candidates = list(values) if values else [ROOT / value for value in _DEFAULT_ENSEMBLE_CHECKPOINTS]
    resolved: list[Path] = []
    for value in candidates:
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        path = path.resolve()
        if path.is_file():
            resolved.append(path)
    return resolved


def _run_dense_collector(
    *,
    args: argparse.Namespace,
    forks_path: Path,
    dense_dir: Path,
) -> dict[str, Any]:
    """Convert orientation forks into a hash-bound dense-v2 artifact."""

    command = [
        sys.executable,
        str(ROOT / "scripts" / "collect_dense_decision_transitions.py"),
        "--forks", str(forks_path.resolve()),
        "--typed-vocab", str(args.typed_vocab.resolve()),
        "--policy-registry", str(args.policy_registry.resolve()),
        "--pin", str(args.pin.resolve()),
        "--simulator-root", str(args.simulator_root.resolve()),
        "--source-count", str(max(1, int(args.dense_source_count or len(args._all_sources)))),
        "--expected-split", "validation",
        "--max-actions", str(max(1, int(args.dense_max_actions or args.actions))),
        "--future-seeds", str(max(1, int(args.dense_future_seeds or args.future_seeds))),
        "--selection-seed", str(int(args.seed)),
        "--policy-device", str(args.policy_device),
        "--wall-clock-cap", str(float(args.wall_clock_cap)),
        "--out-dir", str(dense_dir.resolve()),
        "--mirror-count", str(max(0, int(args.dense_mirror_count))),
        "--mirror-min-rate", str(float(args.dense_mirror_min_rate)),
    ]
    # Every production orientation artifact is expected to carry matched pair
    # provenance.  The dense collector verifies it before writing rows.
    command.append("--require-matched-orientations")
    dense_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    (dense_dir / "collector_stdout.log").write_text(result.stdout or "", encoding="utf-8")
    (dense_dir / "collector_stderr.log").write_text(result.stderr or "", encoding="utf-8")
    manifest_path = dense_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            "dense collector did not produce a manifest; "
            f"exit={result.returncode}, see {dense_dir / 'collector_stderr.log'}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "command": " ".join(command),
        "returncode": int(result.returncode),
        "out_dir": str(dense_dir.resolve()),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
        "status": manifest.get("status"),
        "gate_reasons": manifest.get("gate_reasons") or [],
        "ready_for_dynamics": bool(manifest.get("status") == "ready_for_dynamics"),
        "source_count": manifest.get("source_count"),
        "transition_count": manifest.get("transition_count"),
        "collector_stdout": str(dense_dir / "collector_stdout.log"),
        "collector_stderr": str(dense_dir / "collector_stderr.log"),
    }


def _run_v3a_recensor(
    *,
    args: argparse.Namespace,
    forks_path: Path,
    recensor_dir: Path,
    target_policy_id: str,
) -> dict[str, Any]:
    """Re-run only unresolved target-policy rows at the long horizon.

    The orientation pilot deliberately uses a shorter horizon for throughput.
    Before dense conversion, unresolved rows from the frozen V3a continuation
    are replaced at the configured 48-turn horizon.  MaxDamage rows and all
    existing terminal rows remain untouched so the common-random-number and
    candidate surfaces do not change underneath the dense evaluator.
    """

    recensor_dir = recensor_dir.resolve()
    recensor_dir.mkdir(parents=True, exist_ok=True)
    report_path = recensor_dir / "recensor_report.json"
    output_forks = recensor_dir / "forks.jsonl"
    output_sources = recensor_dir / "sources.jsonl"

    # A prior post-processing crash may have left a valid partial recensor
    # artifact.  Reuse it before scanning the multi-gigabyte source-bearing
    # input again; the report records the exact requested-key count.
    if args.resume and report_path.is_file() and output_forks.is_file() and output_sources.is_file():
        prior = json.loads(report_path.read_text(encoding="utf-8"))
        prior_filter = {str(value) for value in (prior.get("opponent_policy_filter") or ())}
        if (
            prior.get("status") in {"completed", "incomplete", "completed_with_failures"}
            and int(prior.get("horizon") or 0) == int(args.recensor_v3a_horizon)
            and prior_filter == {str(target_policy_id)}
        ):
            return {
                "status": "reused",
                "prior_status": str(prior.get("status") or "unknown"),
                "target_policy_id": str(target_policy_id),
                "horizon": int(args.recensor_v3a_horizon),
                "input": str(forks_path.resolve()),
                "report": str(report_path.resolve()),
                "forks": str(output_forks.resolve()),
                "sources": str(output_sources.resolve()),
                "requested_rows": int(prior.get("unique_censored_keys_requested") or 0),
                "replacement_rows": int(prior.get("replacement_rows") or 0),
                "failures": int(len(prior.get("failures") or [])),
                "report_sha256": _sha256(report_path),
            }

    # Do not retain the multi-gigabyte artifact merely to decide whether a
    # targeted recensor pass is needed.  The recensor subprocess performs its
    # own source-interned load when it actually has work to do.
    unresolved_count = _count_unresolved_target_rows(forks_path, target_policy_id)
    if args.skip_v3a_recensor:
        return {
            "status": "skipped",
            "target_policy_id": str(target_policy_id),
            "horizon": int(args.recensor_v3a_horizon),
            "input": str(forks_path.resolve()),
            "requested_rows": unresolved_count,
            "replacement_rows": 0,
        }
    if not unresolved_count:
        return {
            "status": "not_needed",
            "target_policy_id": str(target_policy_id),
            "horizon": int(args.recensor_v3a_horizon),
            "input": str(forks_path.resolve()),
            "requested_rows": 0,
            "replacement_rows": 0,
        }

    command = [
        sys.executable,
        str(ROOT / "scripts" / "recensor_counterfactual_forks.py"),
        "--forks", str(forks_path.resolve()),
        "--typed-vocab", str(args.typed_vocab.resolve()),
        "--policy-registry", str(args.policy_registry.resolve()),
        "--pin", str(args.pin.resolve()),
        "--simulator-root", str(args.simulator_root.resolve()),
        "--horizon", str(int(args.recensor_v3a_horizon)),
        "--wall-clock-cap", str(float(args.recensor_wall_clock_cap)),
        "--policy-device", str(args.policy_device),
        "--out-dir", str(recensor_dir),
        "--opponent-policy-ids", str(target_policy_id),
    ]
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    stdout_path = recensor_dir / "stdout.log"
    stderr_path = recensor_dir / "stderr.log"
    stdout_path.write_text(result.stdout or "", encoding="utf-8")
    stderr_path.write_text(result.stderr or "", encoding="utf-8")
    if not report_path.is_file() or not output_forks.is_file() or not output_sources.is_file():
        raise RuntimeError(
            "V3a recensor did not produce complete artifacts; "
            f"exit={result.returncode}, see {stderr_path}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if result.returncode != 0 and report.get("status") not in {"completed", "incomplete"}:
        raise RuntimeError(
            "V3a recensor failed; "
            f"exit={result.returncode}, status={report.get('status')!r}, see {stderr_path}"
        )
    # The recensor helper writes a fully merged artifact even when an
    # individual malformed choice cannot be replayed.  Preserve that row as
    # censored and let the downstream per-side/per-policy censor gate decide;
    # rejecting the whole 96-pair run would discard thousands of valid
    # replacements.  A non-empty failure list remains explicit provenance.
    partial = bool(report.get("failures")) or report.get("status") != "completed"
    if partial:
        print(
            "[orientation-validation] V3a recensor retained a partial artifact "
            f"with {len(report.get('failures') or [])} unreplayed row(s); "
            "those rows remain censored for the dense gate",
            file=sys.stderr,
            flush=True,
        )
    return {
        "status": "partial" if partial else "completed",
        "target_policy_id": str(target_policy_id),
        "horizon": int(args.recensor_v3a_horizon),
        "input": str(forks_path.resolve()),
        "report": str(report_path.resolve()),
        "forks": str(output_forks.resolve()),
        "sources": str(output_sources.resolve()),
        "requested_rows": unresolved_count,
        "replacement_rows": int(report.get("replacement_rows") or 0),
        "failures": int(len(report.get("failures") or [])),
        "report_sha256": _sha256(report_path),
        "stdout": str(stdout_path.resolve()),
        "stderr": str(stderr_path.resolve()),
    }


def _run_dense_ensemble(
    *,
    args: argparse.Namespace,
    dense_dir: Path,
    checkpoints: Sequence[Path],
    allow_blocked: bool,
    native_report: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all frozen checkpoints and build the equal-weight ensemble."""

    reports_dir = dense_dir / "ensemble_evaluations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    evaluation_rows: list[dict[str, Any]] = []
    report_paths: list[Path] = []
    for index, checkpoint in enumerate(checkpoints):
        output = reports_dir / f"checkpoint_{index:02d}.json"
        command = [
            sys.executable,
            str(ROOT / "scripts" / "evaluate_dense_dynamics_checkpoint.py"),
            "--artifact", str(dense_dir.resolve()),
            "--checkpoint", str(checkpoint),
            "--out", str(output.resolve()),
            "--split", "all",
            "--batch-size", str(max(1, int(args.dense_eval_batch_size))),
            "--device", str(args.dense_eval_device),
            "--hidden-opponent",
            "--include-group-details",
        ]
        if allow_blocked:
            command.append("--allow-blocked")
        result = subprocess.run(
            command,
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        (reports_dir / f"checkpoint_{index:02d}.stdout.log").write_text(result.stdout or "", encoding="utf-8")
        (reports_dir / f"checkpoint_{index:02d}.stderr.log").write_text(result.stderr or "", encoding="utf-8")
        item = {
            "checkpoint": str(checkpoint),
            "output": str(output),
            "returncode": int(result.returncode),
            "stdout": str(reports_dir / f"checkpoint_{index:02d}.stdout.log"),
            "stderr": str(reports_dir / f"checkpoint_{index:02d}.stderr.log"),
        }
        if result.returncode == 0 and output.is_file():
            report_paths.append(output)
            item["status"] = "ok"
        else:
            item["status"] = "failed"
        evaluation_rows.append(item)

    ensemble_path = dense_dir / "frozen_ensemble_report.json"
    if len(report_paths) >= 2:
        ensemble = build_dense_ensemble_report(
            report_paths,
            bootstrap_replicates=max(100, int(args.dense_bootstrap_replicates)),
            seed=int(args.seed),
            native_report_path=native_report,
        )
        ensemble_path.write_text(json.dumps(ensemble, indent=2, ensure_ascii=False), encoding="utf-8")
        ensemble_summary = {
            "status": "ok",
            "report": str(ensemble_path.resolve()),
            "report_sha256": _sha256(ensemble_path),
            "reports": [str(path.resolve()) for path in report_paths],
            "seed_count": len(report_paths),
            "model_regret": ensemble.get("ensemble", {}).get("summary", {}).get("regret"),
        }
    else:
        ensemble_summary = {
            "status": "insufficient_reports",
            "report": None,
            "reports": [str(path.resolve()) for path in report_paths],
            "seed_count": len(report_paths),
        }
    return {
        "checkpoints": [str(path.resolve()) for path in checkpoints],
        "native_report": str(native_report.resolve()) if native_report is not None else None,
        "evaluations": evaluation_rows,
        "ensemble": ensemble_summary,
    }


def _run_native_max_damage(
    *,
    args: argparse.Namespace,
    dense_dir: Path,
) -> dict[str, Any]:
    """Bind the simulator-native pre-turn MaxDamage baseline to this artifact."""

    report_path = dense_dir / "native_max_damage_report.json"
    stdout_path = dense_dir / "native_max_damage.stdout.log"
    stderr_path = dense_dir / "native_max_damage.stderr.log"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate_dense_policy_baselines.py"),
        "--artifact", str(dense_dir.resolve()),
        "--simulator-root", str(args.simulator_root.resolve()),
        "--pin", str(args.pin.resolve()),
        "--out", str(report_path.resolve()),
        "--bootstrap-replicates", str(max(100, int(args.dense_bootstrap_replicates))),
    ]
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    stdout_path.write_text(result.stdout or "", encoding="utf-8")
    stderr_path.write_text(result.stderr or "", encoding="utf-8")
    if result.returncode != 0 or not report_path.is_file():
        raise RuntimeError(
            "simulator-native MaxDamage evaluation failed; "
            f"exit={result.returncode}, see {stderr_path}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("decoder_contract") != "showdown_max_damage_v1":
        raise RuntimeError(
            "native MaxDamage report has an unexpected decoder contract: "
            f"{report.get('decoder_contract')!r}"
        )
    return {
        "status": "completed",
        "command": " ".join(command),
        "report": str(report_path.resolve()),
        "report_sha256": _sha256(report_path),
        "stdout": str(stdout_path.resolve()),
        "stderr": str(stderr_path.resolve()),
        "groups_total": report.get("groups_total"),
        "groups_scored": report.get("groups_scored"),
        "groups_unavailable": report.get("groups_unavailable"),
        "coverage": report.get("coverage"),
    }


def _pilot_args(args: argparse.Namespace) -> argparse.Namespace:
    """Adapt this runner's arguments to the general-team pilot helper."""

    return SimpleNamespace(
        states_per_battle=args.states_per_battle,
        actions=args.actions,
        future_seeds=args.future_seeds,
        adaptive_future_seeds=args.adaptive_future_seeds,
        tie_tolerance=args.tie_tolerance,
        horizon=args.horizon,
        censored_horizon=args.censored_horizon,
        max_state_requests=args.max_state_requests,
        phase_quotas=args.phase_quotas,
        strata_quotas=args.strata_quotas,
        wall_clock_cap=args.wall_clock_cap,
        simulator_root=args.simulator_root,
        pin=args.pin,
        typed_vocab=args.typed_vocab,
        battle_id_prefix=args.battle_id_prefix,
        team_orders=args.team_orders,
        policy_device=args.policy_device,
        resume=args.resume,
        corpus_manifest_sha256=args.corpus_manifest_sha256,
        corpus_manifest=args.corpus_manifest,
        split=args.split,
        out_dir=args.out_dir,
    )


def _parse_required_slices(value: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in str(value).split(",") if part.strip())
    unknown = [name for name in names if name not in _SLICE_ALIASES]
    if unknown:
        raise ValueError(f"unknown required slice(s): {unknown}; choices={sorted(_SLICE_ALIASES)}")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-manifest", type=Path, default=Path("teams/reg_mb_general_v2/manifest.json"))
    parser.add_argument("--policy-registry", type=Path, default=Path("config/counterfactual/policy_registry_v2.json"))
    parser.add_argument("--typed-vocab", type=Path, default=Path("config/datasets/reg_mb_typed_vocab_v2.json"))
    parser.add_argument(
        "--schedule",
        type=Path,
        default=None,
        help="reuse a prepared matched-orientation schedule; the requested prefix is copied and rehashed",
    )
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--pairs", type=int, default=96, help="Maximum true p1/p2 orientation pairs to schedule")
    parser.add_argument("--min-pairs", type=int, default=72, help="Minimum completed pairs before precision stopping is allowed")
    parser.add_argument("--precision-half-width", type=float, default=0.08)
    parser.add_argument("--min-slice-pairs", type=int, default=4)
    parser.add_argument(
        "--required-slices",
        default="ordinary,forced_switch,one_side_endgame,mutual_endgame",
        help="Comma-separated slice names that must appear on both orientations",
    )
    parser.add_argument("--states-per-battle", type=int, default=6)
    parser.add_argument("--actions", type=int, default=6)
    parser.add_argument("--future-seeds", type=int, default=4)
    parser.add_argument("--adaptive-future-seeds", type=int, default=4)
    parser.add_argument("--tie-tolerance", type=float, default=0.05)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--censored-horizon", type=int, default=32)
    parser.add_argument(
        "--recensor-v3a-horizon",
        type=int,
        default=48,
        help="re-run unresolved recovered-V3a rows at this horizon before dense conversion (default: 48)",
    )
    parser.add_argument(
        "--recensor-wall-clock-cap",
        type=float,
        default=60.0,
        help="per-row wall-clock cap for the targeted V3a recensor pass",
    )
    parser.add_argument(
        "--skip-v3a-recensor",
        action="store_true",
        help="diagnostic-only override; leave unresolved V3a rows censored",
    )
    parser.add_argument("--max-state-requests", type=int, default=64)
    parser.add_argument("--phase-quotas", default="early=1,middle=2,late=2")
    parser.add_argument("--strata-quotas", default="forced_switch=1,endgame=1,low_hp=1,choice_lock=1")
    parser.add_argument("--family-pool-size", type=int, default=None)
    parser.add_argument(
        "--shared-pair-rollout-seed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use one future seed for both members of each orientation pair (default: enabled)",
    )
    parser.add_argument(
        "--allow-partial-family-orientations",
        action="store_true",
        help="Smoke-test override; production validation requires every sampled family in both orientations",
    )
    parser.add_argument("--wall-clock-cap", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--battle-id-prefix", default="orientation_validation_v1")
    parser.add_argument("--team-orders", default="1234,1256,1356,3456")
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/counterfactual_orientation_validation_v1"))
    parser.add_argument(
        "--dense-artifact-dir",
        type=Path,
        default=None,
        help="dense-v2 artifact directory (defaults to <out-dir>/dense_v2)",
    )
    parser.add_argument(
        "--dense-source-count",
        type=int,
        default=0,
        help="number of source states to convert; zero converts every collected source",
    )
    parser.add_argument("--dense-max-actions", type=int, default=0)
    parser.add_argument("--dense-future-seeds", type=int, default=0)
    parser.add_argument("--dense-mirror-count", type=int, default=8)
    parser.add_argument("--dense-mirror-min-rate", type=float, default=0.8)
    parser.add_argument("--dense-eval-device", default="cpu")
    parser.add_argument("--dense-eval-batch-size", type=int, default=64)
    parser.add_argument("--dense-bootstrap-replicates", type=int, default=2000)
    parser.add_argument(
        "--max-censor-rate",
        type=float,
        default=0.05,
        help="maximum per-side/per-opponent censor rate for the dense precision gate (default: 5%%)",
    )
    parser.add_argument(
        "--dense-ensemble-checkpoints",
        nargs="*",
        type=Path,
        default=None,
        help="explicit frozen ensemble checkpoints; defaults to the three validated V3a seeds",
    )
    parser.add_argument(
        "--skip-dense-evaluation",
        action="store_true",
        help="write the dense artifact but defer checkpoint evaluation",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.pairs <= 0 or args.min_pairs <= 0 or args.min_pairs > args.pairs:
        raise SystemExit("require 0 < --min-pairs <= --pairs")
    if args.precision_half_width <= 0 or args.min_slice_pairs <= 0:
        raise SystemExit("precision-half-width and min-slice-pairs must be positive")
    if args.dense_source_count < 0 or args.dense_max_actions < 0 or args.dense_future_seeds < 0:
        raise SystemExit("dense source/action/seed limits must be non-negative")
    if args.recensor_v3a_horizon <= 0 or args.recensor_wall_clock_cap <= 0:
        raise SystemExit("V3a recensor horizon and wall-clock cap must be positive")
    if args.dense_mirror_count < 0 or not 0.0 < args.dense_mirror_min_rate <= 1.0:
        raise SystemExit("dense mirror count/rate is invalid")
    if args.dense_eval_batch_size <= 0 or args.dense_bootstrap_replicates <= 0:
        raise SystemExit("dense evaluation batch size and bootstrap replicates must be positive")
    if not 0.0 <= args.max_censor_rate <= 1.0:
        raise SystemExit("max-censor-rate must be between 0 and 1")
    required_slices = _parse_required_slices(args.required_slices)
    # This runner is intentionally validation-only.  It cannot accidentally
    # consume training or sealed holdout rows through a flag typo.
    args.split = "validation"
    for name in ("corpus_manifest", "policy_registry", "typed_vocab", "pin"):
        value = Path(getattr(args, name)).resolve()
        if not value.is_file():
            raise SystemExit(f"required artifact not found: {value}")
        setattr(args, name, value)
    args.simulator_root = args.simulator_root.resolve()
    args.out_dir = args.out_dir.resolve()
    args.dense_artifact_dir = (
        (args.out_dir / "dense_v2")
        if args.dense_artifact_dir is None
        else Path(args.dense_artifact_dir).resolve()
    )
    corpus = load_team_corpus(args.corpus_manifest, require_nonempty=True, require_showdown_verified=True)
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    if registry.team_binding_mode != "scheduler_bound":
        raise SystemExit("orientation validation requires a scheduler_bound policy registry")
    if registry.target_policy_id != "bc_v3a_typed_recovered" or registry.target.checkpoint is None:
        raise SystemExit("orientation validation is bound to recovered typed V3a")
    if registry.target.team_path is not None:
        raise SystemExit("scheduler-bound target must not carry a fixed team path")
    args.corpus_manifest_sha256 = _sha256(args.corpus_manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    schedule_source_path: Path | None = None
    schedule_source_sha256: str | None = None
    if args.schedule is not None:
        schedule_source_path = Path(args.schedule).resolve()
        if not schedule_source_path.is_file():
            raise SystemExit(f"prepared schedule not found: {schedule_source_path}")
        schedule_source_sha256 = _sha256(schedule_source_path)
        full_schedule = load_team_schedule(schedule_source_path, corpus, split="validation")
        if not bool(full_schedule.get("matched_orientations")):
            raise SystemExit("prepared schedule must be matched_orientations=true")
        schedule = _trim_orientation_schedule(full_schedule, args.pairs)
    else:
        scheduled_battles = int(args.pairs) * 2
        schedule = materialize_team_schedule(
            corpus,
            split="validation",
            battles=scheduled_battles,
            seed=args.seed,
            avoid_same_family=True,
            family_pool_size=args.family_pool_size,
            matched_orientations=True,
        )
    if args.shared_pair_rollout_seed:
        schedule = _share_pair_rollout_seeds(schedule)
    schedule_path = args.out_dir / "team_schedule.json"
    save_team_schedule(schedule, schedule_path)
    schedule = load_team_schedule(schedule_path, corpus, split="validation")
    missing_orientation = [
        family
        for family, counts in (schedule.get("learner_family_orientation_counts") or {}).items()
        if not counts.get("candidate_challenges") or not counts.get("opponent_challenges")
    ]
    if missing_orientation and not args.allow_partial_family_orientations:
        raise SystemExit(
            "schedule does not cover both orientations for every sampled learner family: "
            f"{missing_orientation[:8]} (use --allow-partial-family-orientations only for a smoke test)"
        )
    args.corpus_manifest_sha256 = _sha256(args.corpus_manifest)
    (args.out_dir / "collection_config.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "collection": "fresh_matched_orientation_validation",
                "authoritative_regulation": AUTHORITATIVE_REGULATION,
                "split": "validation",
                "holdout_sealed": True,
                "target_policy_id": registry.target_policy_id,
                "policy_registry": str(args.policy_registry),
                "policy_registry_sha256": registry.registry_sha256,
                "corpus_manifest": str(args.corpus_manifest),
                "corpus_manifest_sha256": args.corpus_manifest_sha256,
                "schedule_sha256": schedule["sha256"],
                "schedule_source": str(schedule_source_path) if schedule_source_path else None,
                "schedule_source_sha256": schedule_source_sha256,
                "pairs_max": args.pairs,
                "min_pairs": args.min_pairs,
                "precision_half_width": args.precision_half_width,
                "min_slice_pairs": args.min_slice_pairs,
                "required_slices": list(required_slices),
                "allow_partial_family_orientations": bool(args.allow_partial_family_orientations),
                "shared_pair_rollout_seed": bool(args.shared_pair_rollout_seed),
                "future_seeds": args.future_seeds,
                "adaptive_future_seeds": args.adaptive_future_seeds,
                "horizon": args.horizon,
                "censored_horizon": args.censored_horizon,
                "recensor_v3a_horizon": args.recensor_v3a_horizon,
                "recensor_wall_clock_cap": args.recensor_wall_clock_cap,
                "skip_v3a_recensor": bool(args.skip_v3a_recensor),
                "phase_quotas": args.phase_quotas,
                "strata_quotas": args.strata_quotas,
                "dense_artifact_dir": str(args.dense_artifact_dir),
                "dense_target_contract": "dense-v2 next comparable decision boundary",
                "dense_precision_metric": "fixed_ensemble_hidden_policy_weighted_regret_delta_vs_v3a",
                "max_censor_rate": args.max_censor_rate,
                "native_max_damage_report": "dense_v2/native_max_damage_report.json",
                "dense_ensemble_checkpoints": [
                    str(path.resolve()) for path in _resolve_ensemble_checkpoints(args.dense_ensemble_checkpoints)
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not args.execute:
        report = _summary(
            schedule=schedule,
            sources=[],
            forks=[],
            args=args,
            registry=registry,
            registry_path=args.policy_registry,
            status="dry_run",
        )
        report["schedule_source"] = str(schedule_source_path) if schedule_source_path else None
        report["schedule_source_sha256"] = schedule_source_sha256
        report["precision_stopping"] = {
            "rule": "fixed-ensemble hidden-policy-weighted regret delta versus V3a",
            "required_slices": list(required_slices),
            "min_pairs": args.min_pairs,
            "precision_half_width_target": args.precision_half_width,
            "max_censor_rate": args.max_censor_rate,
            "terminal_return_diagnostic": "not used for collection stopping",
            "recensor_v3a": "pending_execution",
            "native_max_damage": "pending_execution",
            "dense_artifact": "pending_execution",
            "status": "pending_execution",
        }
        report_path = args.out_dir / "collection_report.json"
        report["report"] = str(report_path)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    pilot_args = _pilot_args(args)
    sources_path = args.out_dir / "sources.jsonl"
    forks_path = args.out_dir / "forks.jsonl"
    all_sources: list[dict[str, Any]] = []
    all_forks: list[dict[str, Any]] = []
    precision_trace: list[dict[str, Any]] = []
    completed_pairs = 0
    assignments = list(schedule.get("assignments") or [])

    # A post-collection crash should not force another pass through Showdown
    # (or another multi-gigabyte in-memory aggregation).  When every episode
    # has its own completed pilot artifact, reuse the consolidated files and
    # retain only compact fork metadata for summary statistics.  The full
    # source-bearing files remain on disk for recensoring and dense conversion.
    resumed = False
    if args.resume and sources_path.is_file() and forks_path.is_file():
        episode_artifacts_complete = all(
            (args.out_dir / "runs" / f"episode_{int(assignment['episode_index']):04d}" / "pilot" / "pilot_sources.jsonl").is_file()
            and (args.out_dir / "runs" / f"episode_{int(assignment['episode_index']):04d}" / "pilot" / "pilot_forks.jsonl").is_file()
            for assignment in assignments
        )
        if episode_artifacts_complete:
            try:
                candidate_sources = _read_jsonl(sources_path)
                candidate_forks = _read_jsonl_compact(forks_path)
                pair_sides: dict[str, set[str]] = defaultdict(set)
                for source in candidate_sources:
                    pair_id = _source_pair_id(source)
                    side = str(source.get("agent_side") or "")
                    if pair_id and side in {"p1", "p2"}:
                        pair_sides[pair_id].add(side)
                completed_pair_ids = {
                    pair_id for pair_id, sides in pair_sides.items() if sides == {"p1", "p2"}
                }
                expected_pairs = len(assignments) // 2
                if expected_pairs and len(completed_pair_ids) >= expected_pairs:
                    all_sources = candidate_sources
                    all_forks = candidate_forks
                    completed_pairs = len(completed_pair_ids)
                    resumed = True
                    precision_trace.append(
                        {
                            "completed_pairs": completed_pairs,
                            "resumed_from_consolidated_artifact": True,
                            "source_count": len(all_sources),
                            "fork_count": len(all_forks),
                        }
                    )
                    print(
                        f"[orientation-validation] resuming post-processing from {completed_pairs} completed pairs "
                        f"({len(all_sources)} sources, {len(all_forks)} fork metadata rows)",
                        flush=True,
                    )
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                print(
                    f"[orientation-validation] existing consolidated artifact is not reusable: {exc}; "
                    "falling back to per-episode reuse",
                    file=sys.stderr,
                    flush=True,
                )

    if not resumed:
        seen_sources: set[str] = set()
        for index in range(0, len(assignments), 2):
            pair_assignments = assignments[index : index + 2]
            if len(pair_assignments) < 2:
                break
            for assignment in pair_assignments:
                episode = int(assignment["episode_index"])
                run_dir = args.out_dir / "runs" / f"episode_{episode:04d}"
                sources, forks = _run_pilot(
                    assignment=assignment,
                    args=pilot_args,
                    registry_path=args.policy_registry,
                    target_policy_id=registry.target_policy_id,
                    run_dir=run_dir,
                    registry_sha256=registry.registry_sha256,
                )
                for source in sources:
                    source_hash = str(source.get("source_state_hash") or "")
                    if source_hash in seen_sources:
                        raise RuntimeError(f"source-state hash collision across schedule: {source_hash}")
                    seen_sources.add(source_hash)
                all_sources.extend(sources)
                all_forks.extend(forks)
            completed_pairs += 1
            precision = orientation_precision(
                all_sources,
                all_forks,
                bootstrap_seed=args.seed + completed_pairs,
                required_slices=required_slices,
                min_slice_pairs=args.min_slice_pairs,
            )
            stop = precision_stop(
                precision,
                completed_pairs=completed_pairs,
                min_pairs=args.min_pairs,
                precision_half_width=args.precision_half_width,
            )
            precision_trace.append({"completed_pairs": completed_pairs, "precision": precision, "stop": stop})
            print(
                f"[orientation-validation] pair {completed_pairs}/{args.pairs}: "
                f"usable={precision['pair_count_with_both_terminal_sides']} "
                f"half_width={precision['p2_minus_p1_half_width']} stop={stop['stop']}",
                flush=True,
            )
            # The old terminal-row statistic is retained as a diagnostic only.
            # It is candidate/censor weighted and cannot stop a matched
            # orientation collection.  The authoritative precision decision is
            # computed after dense-v2 conversion from the fixed ensemble below.

        _write_jsonl(sources_path, all_sources)
        _write_jsonl(forks_path, all_forks)
    recensoring: dict[str, Any] | None = None
    recensor_dir = args.out_dir / "recensor_v3a"
    recensoring = _run_v3a_recensor(
        args=args,
        forks_path=forks_path,
        recensor_dir=recensor_dir,
        target_policy_id=registry.target_policy_id,
    )
    if recensoring.get("status") in {"completed", "reused"}:
        recensored_forks = Path(str(recensoring["forks"]))
        recensored_sources = Path(str(recensoring["sources"]))
        # Keep the original pilot artifact for provenance, but evaluate and
        # convert the recensored V3a view so unresolved rows cannot silently
        # affect the dense precision gate.
        all_forks = _read_jsonl_compact(recensored_forks)
        all_sources = _read_jsonl(recensored_sources)
        forks_path = recensored_forks
        sources_path = recensored_sources
    final_precision = orientation_precision(
        all_sources,
        all_forks,
        bootstrap_seed=args.seed,
        required_slices=required_slices,
        min_slice_pairs=args.min_slice_pairs,
    )
    final_stop = precision_stop(
        final_precision,
        completed_pairs=completed_pairs,
        min_pairs=args.min_pairs,
        precision_half_width=args.precision_half_width,
    )
    # Convert the self-contained terminal pilot rows into the versioned
    # dense-v2 transition artifact before evaluating any model.  Keep the
    # complete source list available to the helper so a zero CLI limit means
    # "all collected sources".
    args._all_sources = all_sources
    dense_collection: dict[str, Any] | None = None
    dense_evaluation: dict[str, Any] | None = None
    native_max_damage: dict[str, Any] | None = None
    dense_precision: dict[str, Any] | None = None
    dense_precision_decision: dict[str, Any] | None = None
    dense_error: str | None = None
    censoring_summary = _censoring_by_side_and_opponent_policy(all_sources, all_forks)
    try:
        dense_collection = _run_dense_collector(
            args=args,
            forks_path=forks_path,
            dense_dir=args.dense_artifact_dir,
        )
        native_max_damage = _run_native_max_damage(
            args=args,
            dense_dir=args.dense_artifact_dir,
        )
        checkpoints = _resolve_ensemble_checkpoints(args.dense_ensemble_checkpoints)
        if not args.skip_dense_evaluation and checkpoints:
            dense_evaluation = _run_dense_ensemble(
                args=args,
                dense_dir=args.dense_artifact_dir,
                checkpoints=checkpoints,
                allow_blocked=not bool(dense_collection.get("ready_for_dynamics")),
                native_report=Path(str(native_max_damage["report"])) if native_max_damage else None,
            )
            ensemble_path = dense_evaluation.get("ensemble", {}).get("report")
            if ensemble_path:
                ensemble_report = json.loads(Path(ensemble_path).read_text(encoding="utf-8"))
                dense_precision = hidden_ensemble_precision(
                    ensemble_report,
                    bootstrap_seed=args.seed,
                    draws=max(100, int(args.dense_bootstrap_replicates)),
                    required_slices=required_slices,
                    min_slice_pairs=args.min_slice_pairs,
                )
                dense_precision_decision = ensemble_precision_stop(
                    dense_precision,
                    completed_pairs=completed_pairs,
                    min_pairs=args.min_pairs,
                    precision_half_width=args.precision_half_width,
                    censoring_by_side_and_policy=censoring_summary,
                    max_censor_rate=args.max_censor_rate,
                )
    except Exception as exc:  # pragma: no cover - exercised by real simulator runs
        dense_error = repr(exc)
        print(f"[orientation-validation] dense conversion/evaluation failed: {exc}", file=sys.stderr, flush=True)
    report = _summary(
        schedule=schedule,
        sources=all_sources,
        forks=all_forks,
        args=args,
        registry=registry,
        registry_path=args.policy_registry,
        status="completed",
    )
    report["schedule_source"] = str(schedule_source_path) if schedule_source_path else None
    report["schedule_source_sha256"] = schedule_source_sha256
    report["censoring_by_side_and_opponent_policy"] = censoring_summary
    report.update(
        {
            "orientation_pair_count_scheduled": args.pairs,
            "orientation_pair_count_completed": completed_pairs,
            "precision_stopping": {
                "rule": "fixed-ensemble hidden-policy-weighted regret delta versus V3a",
                "required_slices": list(required_slices),
                "max_censor_rate": args.max_censor_rate,
                "trace": precision_trace,
                "terminal_return_diagnostic": {
                    "final": final_precision,
                    "decision": final_stop,
                    "used_for_stopping": False,
                },
                "dense_ensemble": {
                    "precision": dense_precision,
                    "decision": dense_precision_decision,
                    "used_for_stopping": dense_precision is not None,
                },
            },
            "fresh_artifact": {
                "sources": str(sources_path),
                "forks": str(forks_path),
                "sources_sha256": _sha256(sources_path),
                "forks_sha256": _sha256(forks_path),
                "pilot_sources": str(args.out_dir / "sources.jsonl"),
                "pilot_forks": str(args.out_dir / "forks.jsonl"),
            },
            "recensor_v3a": recensoring,
            "dense_artifact": dense_collection,
            "native_max_damage": native_max_damage,
            "dense_ensemble_evaluation": dense_evaluation,
            "dense_error": dense_error,
            "status_note": (
                "Fresh validation-only artifact.  Every orientation pair is scheduler-bound and the sealed holdout "
                "was not read.  Dense-v2 fixed-ensemble precision is the authoritative collection statistic; "
                "terminal fork returns remain a diagnostic only."
            ),
        }
    )
    report["precision_stopping"]["censoring_by_side_and_opponent_policy"] = report[
        "censoring_by_side_and_opponent_policy"
    ]
    report_path = args.out_dir / "collection_report.json"
    report["report"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "completed_pairs": completed_pairs,
        "terminal_precision_stop": final_stop,
        "dense_precision_stop": dense_precision_decision,
        "dense_artifact": dense_collection,
        "dense_ensemble": dense_evaluation,
    }, indent=2))


if __name__ == "__main__":
    main()
