"""Build a reviewable dataset from Pokemon Champions live deploy decisions.

The output is intentionally a review corpus, not a BC training tensor. Historical
deploy sessions predate exact token/mask logging, so their human-readable contexts
can be labeled and audited but cannot be reproduced bit-for-bit as training rows.
Future sessions include ``model_input`` in ``model_context.jsonl`` and therefore
become train-ready once a reviewer supplies corrected canonical actions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import AUTHORITATIVE_REGULATION


DEFAULT_ROOT = Path("logs/deploy")
DEFAULT_ANNOTATIONS = Path("data/cv/live_decision_annotations.jsonl")
DEFAULT_EXCLUSIONS = Path("data/cv/live_decision_exclusions.jsonl")
DEFAULT_OUTPUT = Path("data/cv/live_decision_review.jsonl")
DEFAULT_REPORT = Path("docs/live_decision_audit.md")
DEFAULT_QUEUE = Path("data/cv/dagger_review_queue.jsonl")
DEFAULT_CORRECTIONS = Path("data/cv/dagger_corrections.jsonl")
DEFAULT_MANIFEST = Path("data/cv/dagger_manifest.json")

_SETUP_MOVES = {"bulkup", "calmmind"}
_STATUS_MOVES = {
    "bulkup",
    "calmmind",
    "helpinghand",
    "lifedew",
    "protect",
    "ragepowder",
    "roar",
}
_SETUP_STATS = {
    "bulkup": ("atk", "def"),
    "calmmind": ("spa", "spd"),
}
_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
_SEVERITY_POINTS = {"high": 100, "medium": 40, "low": 10}
_EXPECTED_TOKEN_SHAPE = (39, 25)
_EXPECTED_ACTION_SIZE = 107


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            yield row


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return row if isinstance(row, dict) else {}


def _recover_logged_outcome(log_rows: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """Recover a finished result when shutdown missed ``battle_meta.json``.

    The result subtitle and the structured ``battle_outcome`` record are written
    before the UI necessarily reaches a stable RESULTS frame.  Prefer the latest
    explicit outcome over an ``unknown`` boundary marker, but never infer a loss
    from the absence of a result.
    """
    for row in reversed(list(log_rows)):
        outcome = str(row.get("outcome") or "").lower()
        if row.get("kind") not in {"battle_outcome", "battle_end"}:
            continue
        if outcome not in {"win", "loss", "draw"}:
            continue
        return {
            "outcome": outcome,
            "outcome_message": row.get("message") or row.get("outcome_message"),
            "outcome_opponent": row.get("opponent") or row.get("outcome_opponent"),
            "outcome_source": row.get("source") or row.get("outcome_source") or "battle_log",
        }
    return None


def _load_annotations(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in _jsonl(path):
        decision_id = str(row.get("decision_id") or "").strip()
        label = str(row.get("label") or "").strip().lower()
        if decision_id and label in {"good", "questionable", "bad"}:
            out[decision_id] = row
    return out


def _load_exclusions(path: Path | None) -> set[str]:
    if path is None:
        return set()
    return {
        str(row.get("battle_id") or "").strip()
        for row in _jsonl(path)
        if str(row.get("battle_id") or "").strip()
    }


def _validate_correction(
    model_input: Any,
    annotation: Any,
) -> tuple[bool, str]:
    if not isinstance(annotation, dict) or annotation.get("label") != "bad":
        return False, "not_a_bad_review"
    correction = annotation.get("corrected_actions") or {}
    if not isinstance(model_input, dict) or not isinstance(correction, dict):
        return False, "missing_exact_payload"
    tokens = model_input.get("token_ids")
    mask0 = model_input.get("slot_a_mask")
    mask1 = model_input.get("slot_b_mask")
    if (
        not isinstance(tokens, list)
        or len(tokens) != _EXPECTED_TOKEN_SHAPE[0]
        or any(not isinstance(row, list) or len(row) != _EXPECTED_TOKEN_SHAPE[1] for row in tokens)
        or not isinstance(mask0, list)
        or not isinstance(mask1, list)
        or len(mask0) != _EXPECTED_ACTION_SIZE
        or len(mask1) != _EXPECTED_ACTION_SIZE
    ):
        return False, "feature_contract_mismatch"
    try:
        ca0 = int(correction["ca0"])
        ca1 = int(correction["ca1"])
    except (KeyError, TypeError, ValueError):
        return False, "malformed_corrected_actions"
    if not (0 <= ca0 < len(mask0) and 0 <= ca1 < len(mask1)):
        return False, "corrected_action_out_of_range"
    if not bool(mask0[ca0]) or not bool(mask1[ca1]):
        return False, "corrected_action_illegal"
    if not str(annotation.get("rationale") or "").strip():
        return False, "missing_rationale"
    return True, "accepted"


def _battle_group_split(
    decision_id: str,
    *,
    validation_fraction: float,
    seed: int,
) -> str:
    battle_id = "/".join(str(decision_id).split("/")[:2])
    digest = hashlib.sha256(f"{seed}:{battle_id}".encode("utf-8")).digest()
    unit = int.from_bytes(digest[:8], "big") / float(2**64)
    return "validation" if unit < validation_fraction else "train"


def _dagger_priority(row: dict[str, Any]) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []
    for flag in row.get("auto_flags") or []:
        severity = str(flag.get("severity") or "")
        points = _SEVERITY_POINTS.get(severity, 0)
        if points:
            score += points
            reasons.append(f"auto:{flag.get('code')}:{severity}")
    lookahead = row.get("lookahead") or {}
    if isinstance(lookahead, dict) and lookahead.get("changed"):
        score += 60
        reasons.append("policy_search_disagreement")
    belief = row.get("perception_belief") or {}
    try:
        confidence = float(belief.get("decision_confidence"))
    except (AttributeError, TypeError, ValueError):
        confidence = 1.0
    if confidence < 0.6:
        score += 50
        reasons.append("uncertain_perception")
    probabilities = [
        float(value)
        for value in (row.get("policy_probability") or {}).values()
        if value is not None
    ]
    if probabilities and min(probabilities) < 0.2:
        score += 20
        reasons.append("low_policy_probability")
    if row.get("outcome") == "loss":
        score += 5
        reasons.append("loss_context")
    return score, reasons


def build_dagger_artifacts(
    rows: list[dict[str, Any]],
    *,
    validation_fraction: float = 0.2,
    split_seed: int = 20260830,
    hard_example_fraction: float = 0.1,
    minimum_train_corrections: int = 32,
    minimum_validation_corrections: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build a prioritized review queue and exact, legal correction artifact."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if not 0.0 <= hard_example_fraction <= 0.2:
        raise ValueError("hard_example_fraction must be in [0, 0.2]")
    queue: list[dict[str, Any]] = []
    corrections: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    for row in rows:
        model_input = row.get("model_input")
        review = row.get("review")
        accepted, reason = _validate_correction(model_input, review)
        split = _battle_group_split(
            str(row.get("decision_id") or ""),
            validation_fraction=validation_fraction,
            seed=split_seed,
        )
        priority_score, selection_reasons = _dagger_priority(row)
        if accepted:
            correction = (review or {}).get("corrected_actions") or {}
            corrections.append(
                {
                    "schema_version": 1,
                    "decision_id": row.get("decision_id"),
                    "split": split,
                    "train_ready": split == "train",
                    "validation_only": split == "validation",
                    "model_input": model_input,
                    "target_actions": {
                        "ca0": int(correction["ca0"]),
                        "ca1": int(correction["ca1"]),
                    },
                    "review": review,
                    "provenance": {
                        "source": "live_human_review",
                        "domain": "pokemon_champions_cv",
                        "regulation": AUTHORITATIVE_REGULATION,
                        "session": row.get("session"),
                        "battle": row.get("battle"),
                        "timestamp_utc": row.get("timestamp_utc"),
                        "policy_contract": (row.get("context") or {}).get("policy_contract"),
                    },
                }
            )
            continue
        if review:
            rejection_counts[reason] += 1
        if model_input and not review:
            queue.append(
                {
                    "schema_version": 1,
                    "decision_id": row.get("decision_id"),
                    "status": "pending_review",
                    "priority_score": priority_score,
                    "selection_reasons": selection_reasons,
                    "split_reservation": split,
                    "chosen_actions": {"ca0": row.get("ca0"), "ca1": row.get("ca1")},
                    "readable": row.get("readable"),
                    "board": row.get("board"),
                    "outcome": row.get("outcome"),
                    "screenshot": row.get("screenshot"),
                    "model_input": model_input,
                    "provenance": {
                        "source": "live_policy_rollout",
                        "domain": "pokemon_champions_cv",
                        "regulation": AUTHORITATIVE_REGULATION,
                        "session": row.get("session"),
                        "battle": row.get("battle"),
                    },
                }
            )
    queue.sort(key=lambda row: (-int(row["priority_score"]), str(row["decision_id"])))
    split_counts = Counter(str(row["split"]) for row in corrections)
    readiness = {
        "minimum_train_corrections": minimum_train_corrections,
        "minimum_validation_corrections": minimum_validation_corrections,
        "train_count_met": split_counts["train"] >= minimum_train_corrections,
        "validation_count_met": split_counts["validation"] >= minimum_validation_corrections,
        "rehearsal_floor_met": 1.0 - hard_example_fraction >= 0.8,
    }
    readiness["ready_for_dagger_finetune"] = all(
        readiness[key]
        for key in ("train_count_met", "validation_count_met", "rehearsal_floor_met")
    )
    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "queue_rows": len(queue),
        "correction_rows": len(corrections),
        "split_counts": dict(sorted(split_counts.items())),
        "rejected_reviews": dict(sorted(rejection_counts.items())),
        "selection": {
            "signals": [
                "automatic_tactical_flags",
                "policy_search_disagreement",
                "perception_uncertainty",
                "low_policy_probability",
            ],
            "battle_grouped_split": True,
            "validation_fraction": validation_fraction,
            "split_seed": split_seed,
        },
        "mixture": {
            "live_correction_fraction": hard_example_fraction,
            "replay_rehearsal_fraction": 1.0 - hard_example_fraction,
            "maximum_live_correction_fraction": 0.2,
        },
        "readiness": readiness,
    }
    return queue, corrections, manifest


def _parse_hp(value: Any) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\s*/\s*(\d+)", str(value or ""))
    if not match:
        return None
    current, maximum = int(match.group(1)), int(match.group(2))
    return (current, maximum) if maximum > 0 else None


def _living(mons: Any) -> list[dict[str, Any]]:
    if not isinstance(mons, list):
        return []
    out: list[dict[str, Any]] = []
    for mon in mons:
        if not isinstance(mon, dict) or not mon.get("active") or mon.get("fainted"):
            continue
        hp = _parse_hp(mon.get("hp"))
        if hp is not None and hp[0] <= 0:
            continue
        out.append(mon)
    return out


def _action_parts(readable: Any) -> list[str]:
    text = str(readable or "")
    return [part.strip().strip("[]") for part in text.split("|") if part.strip()]


def _action_species_move(action: str) -> tuple[str | None, str | None]:
    match = re.match(r"(?P<species>[^:]+):\s*(?P<move>[^\-]+?)\s*->", action)
    if not match:
        return None, None
    species = re.sub(r"[^a-z0-9]", "", match.group("species").lower())
    move = re.sub(r"[^a-z0-9]", "", match.group("move").lower())
    return species or None, move or None


def _policy_probability(report: dict[str, Any], slot: str, action_index: Any) -> float | None:
    preview = report.get("policy_preview") or {}
    rows = preview.get(f"top5_slot_{slot}") or []
    try:
        wanted = int(action_index)
    except (TypeError, ValueError):
        return None
    for row in rows:
        if int(row.get("idx", -1)) == wanted:
            try:
                return float(row.get("p"))
            except (TypeError, ValueError):
                return None
    return None


def _screenshot_timestamp(path: Path) -> datetime | None:
    match = re.match(r"(\d{8}_\d{6})_", path.name)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def _nearest_decision_screenshot(battle_dir: Path, started: Any) -> str | None:
    try:
        when = datetime.fromisoformat(str(started))
    except (TypeError, ValueError):
        return None
    # Capture naming changed across iterations. Score both the logged wall clock
    # and its local-time representation so UTC and offset-based sessions work.
    when_candidates = [when.replace(tzinfo=None)]
    if when.tzinfo is not None:
        when_candidates.append(when.astimezone().replace(tzinfo=None))
    screen_dir = battle_dir / "screenshots"
    candidates = [path for path in screen_dir.glob("*_turn_decision.png") if path.stat().st_size > 1024]
    if not candidates:
        candidates = [path for path in screen_dir.glob("*.png") if path.stat().st_size > 1024]
    scored: list[tuple[float, Path]] = []
    for path in candidates:
        stamp = _screenshot_timestamp(path)
        if stamp is not None:
            distance = min(abs((stamp - candidate).total_seconds()) for candidate in when_candidates)
            scored.append((distance, path))
    if not scored:
        return None
    distance, path = min(scored, key=lambda item: item[0])
    if distance > 20.0:
        return None
    return path.as_posix()


def _flag(code: str, severity: str, reason: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "reason": reason}


def _automatic_flags(
    row: dict[str, Any],
    *,
    prior_setup: dict[str, tuple[str, int]],
) -> tuple[list[dict[str, str]], dict[str, tuple[str, int]]]:
    report = row.get("context") or {}
    human = report.get("human_state") or {}
    allies = _living(human.get("our_actives"))
    opponents = _living(human.get("opp_actives"))
    actions = _action_parts(row.get("readable"))
    parsed = [_action_species_move(action) for action in actions]
    moves = [move for _species, move in parsed if move]
    flags: list[dict[str, str]] = []

    if not report:
        flags.append(_flag("missing_model_context", "high", "No matching model context record."))
    if not opponents or str(row.get("board") or "").endswith("opp ?"):
        flags.append(
            _flag(
                "opponent_state_missing",
                "high",
                "The decision context has no living opponent identity/HP.",
            )
        )
    if row.get("recoveries"):
        flags.append(
            _flag(
                "control_recovery",
                "low",
                "The submitted action required a control-path retry.",
            )
        )

    chosen_probs = [p for p in (row.get("policy_probability") or {}).values() if p is not None]
    if chosen_probs and min(chosen_probs) < 0.20:
        flags.append(
            _flag(
                "low_policy_confidence",
                "low",
                f"At least one selected slot had masked probability below 0.20 ({min(chosen_probs):.3f}).",
            )
        )

    sole_survivor = len(allies) == 1
    status_moves = [move for move in moves if move in _STATUS_MOVES]
    if sole_survivor and status_moves:
        flags.append(
            _flag(
                "sole_survivor_status_move",
                "medium",
                f"The sole surviving ally selected a non-damaging move: {', '.join(status_moves)}.",
            )
        )

    low_status_users: list[str] = []
    active_by_species = {
        re.sub(r"[^a-z0-9]", "", str(mon.get("species") or "").lower()): mon
        for mon in allies
    }
    for species, move in parsed:
        mon = active_by_species.get(species or "")
        hp = _parse_hp(mon.get("hp")) if mon else None
        if move in _STATUS_MOVES and hp is not None and hp[0] / hp[1] <= 0.25:
            low_status_users.append(f"{mon.get('species')} {hp[0]}/{hp[1]} using {move}")
    if low_status_users:
        flags.append(
            _flag(
                "low_hp_non_damage",
                "high",
                f"A low-HP ally chose a non-damaging move: {', '.join(low_status_users)}.",
            )
        )

    current_setup: dict[str, tuple[str, int]] = {}
    for species, move in parsed:
        if not species or move not in _SETUP_MOVES:
            continue
        previous = prior_setup.get(species)
        count = previous[1] + 1 if previous and previous[0] == move else 1
        current_setup[species] = (move, count)
        if count >= 2:
            severity = "high" if count >= 3 else "medium"
            flags.append(
                _flag(
                    "repeated_setup",
                    severity,
                    f"{species} selected {move} for {count} consecutive decisions.",
                )
            )
        mon = active_by_species.get(species) or {}
        boosts = mon.get("boosts") or {}
        stages = [int(boosts.get(stat, 0)) for stat in _SETUP_STATS[move]]
        if stages and min(stages) >= 3:
            flags.append(
                _flag(
                    "continued_setup_high_boost",
                    "high",
                    f"{species} used {move} while its relevant stages were already {stages}.",
                )
            )

    vulnerable = []
    for mon in opponents:
        hp = _parse_hp(mon.get("hp"))
        if hp is not None and hp[0] / hp[1] <= 0.05:
            vulnerable.append(f"{mon.get('species')} {hp[0]}/{hp[1]}")
    if vulnerable and moves and all(move in _STATUS_MOVES for move in moves):
        flags.append(
            _flag(
                "ko_range_ignored",
                "high",
                f"Only non-damaging moves were chosen with {', '.join(vulnerable)} at <=5% HP.",
            )
        )
    return flags, current_setup


def _control_summary(log_rows: list[dict[str, Any]]) -> dict[str, int]:
    force = [row for row in log_rows if row.get("kind") == "force_switch"]
    switched = [row for row in force if row.get("status") == "switched"]
    # New captures emit an explicit notice after their three-cycle cap. Older
    # captures used a four-cycle cap and had no notice, so only four attempts are
    # authoritative evidence of historical exhaustion; three may have succeeded.
    inferred_force_timeouts = {
        int(row.get("decision_index") or -1)
        for row in force
        if int(row.get("attempt") or 0) >= 4
    }
    explicit_force_timeouts = sum(
        row.get("kind") == "control_notice"
        and row.get("notice") == "force_switch_timeout"
        for row in log_rows
    )
    return {
        "input_timeouts": sum(
            int(row.get("input_timeouts") or 0)
            for row in log_rows
            if row.get("kind") == "battle_end"
        ),
        "forced_switches": len(switched),
        "row4_switches": sum(int(row.get("slot") == 4) for row in switched),
        "dual_position_left": sum(
            int("force_switch.position_left" in (row.get("taps") or [])) for row in switched
        ),
        "recoveries": sum(row.get("kind") == "recovery" for row in log_rows),
        "force_switch_timeouts": max(
            len(inferred_force_timeouts), explicit_force_timeouts
        ),
        "session_interruptions": sum(
            row.get("kind") == "session_interrupted" for row in log_rows
        ),
    }


def collect_decisions(
    root: Path,
    *,
    annotations_path: Path | None = DEFAULT_ANNOTATIONS,
    exclusions_path: Path | None = DEFAULT_EXCLUSIONS,
    include_incomplete: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    annotations = _load_annotations(annotations_path)
    exclusions = _load_exclusions(exclusions_path)
    records: list[dict[str, Any]] = []
    session_names: set[str] = set()
    outcomes: Counter[str] = Counter()
    controls: Counter[str] = Counter()
    skipped_incomplete = 0
    excluded_battles = 0
    completed_battles = 0
    finalized_battles = 0

    for battle_dir in sorted(root.glob("session_*/battles/battle_*")):
        session_name = battle_dir.parents[1].name
        battle_name = battle_dir.name
        battle_id = f"{session_name}/{battle_name}"
        if battle_id in exclusions:
            excluded_battles += 1
            continue
        session_names.add(session_name)
        meta = _load_json(battle_dir / "battle_meta.json")
        log_rows = list(_jsonl(battle_dir / "battle_log.jsonl"))
        recovered_outcome = _recover_logged_outcome(log_rows)
        if recovered_outcome is not None and str(meta.get("outcome") or "").lower() not in {
            "win",
            "loss",
            "draw",
        }:
            meta = {**meta, **recovered_outcome, "outcome_recovered": True}
        outcome_value = str(meta.get("outcome") or "").lower()
        outcome_known = outcome_value in {"win", "loss", "draw"}
        has_finalization = bool(meta.get("ended_utc") and meta.get("outcome"))
        completed = bool(outcome_known or recovered_outcome is not None)
        # Control-path evidence remains useful for interrupted battles even though
        # their decisions are excluded from the policy-quality corpus.
        controls.update(_control_summary(log_rows))
        if not completed and not include_incomplete:
            skipped_incomplete += 1
            continue
        if completed:
            completed_battles += 1
            outcomes[str(meta.get("outcome") or "unknown")] += 1
            finalized_battles += 1
        elif has_finalization:
            # Preserve an explicit boundary finalization in the audit, but do
            # not call it a completed win/loss or expose it as a model-quality
            # battle.  Its result is genuinely unknown.
            outcomes["unknown"] += 1
            finalized_battles += 1

        contexts = {
            int(record.get("report", {}).get("decision_index")): record.get("report") or {}
            for record in _jsonl(battle_dir / "model_context.jsonl")
            if record.get("report", {}).get("decision_index") is not None
        }
        recoveries: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for item in log_rows:
            if item.get("kind") == "recovery" and item.get("decision_index") is not None:
                recoveries[int(item["decision_index"])].append(
                    {
                        "phase": item.get("phase"),
                        "status": item.get("status"),
                        "attempt": item.get("attempt"),
                    }
                )

        battle_records: list[dict[str, Any]] = []
        for decision in (row for row in log_rows if row.get("kind") == "decision"):
            index = int(decision.get("decision_index") or 0)
            decision_id = f"{session_name}/{battle_name}/decision_{index:03d}"
            context = contexts.get(index, {})
            annotation = annotations.get(decision_id)
            row = {
                "decision_id": decision_id,
                "session": session_name,
                "battle": battle_name,
                "decision_index": index,
                "completed_battle": completed,
                "outcome": meta.get("outcome"),
                "timestamp_utc": decision.get("timestamp_utc"),
                "board": decision.get("board"),
                "ca0": decision.get("ca0"),
                "ca1": decision.get("ca1"),
                "readable": decision.get("readable"),
                "taps": decision.get("taps") or [],
                "screenshot": _nearest_decision_screenshot(
                    battle_dir, decision.get("started_utc") or decision.get("timestamp_utc")
                ),
                "policy_probability": {
                    "slot_a": _policy_probability(context, "a", decision.get("ca0")),
                    "slot_b": _policy_probability(context, "b", decision.get("ca1")),
                },
                "recoveries": recoveries.get(index, []),
                "lookahead": decision.get("shadow_lookahead") or decision.get("live_lookahead"),
                "perception_belief": decision.get("perception_belief") or context.get("perception_belief"),
                "context": context,
                "model_input": context.get("model_input"),
                "train_ready": _validate_correction(
                    context.get("model_input"), annotation
                )[0],
                "review": annotation,
            }
            battle_records.append(row)

        prior_setup: dict[str, tuple[str, int]] = {}
        for row in battle_records:
            flags, prior_setup = _automatic_flags(row, prior_setup=prior_setup)
            row["auto_flags"] = flags
            records.append(row)

    flag_counts: Counter[str] = Counter()
    severity_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    for row in records:
        for flag in row.get("auto_flags") or []:
            flag_counts[str(flag.get("code"))] += 1
            severity_counts[str(flag.get("severity"))] += 1
        review = row.get("review") or {}
        if review.get("label"):
            label_counts[str(review["label"])] += 1

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "root": root.as_posix(),
        "sessions": len(session_names),
        "completed_battles": completed_battles,
        "finalized_battles": finalized_battles,
        "skipped_incomplete_battles": skipped_incomplete,
        "excluded_battles": excluded_battles,
        "decisions": len(records),
        "outcomes": dict(outcomes),
        "recovered_outcomes": sum(
            1
            for battle_dir in sorted(root.glob("session_*/battles/battle_*"))
            if _recover_logged_outcome(list(_jsonl(battle_dir / "battle_log.jsonl")))
            and not _load_json(battle_dir / "battle_meta.json").get("ended_utc")
        ),
        "controls": dict(controls),
        "flag_counts": dict(flag_counts),
        "severity_counts": dict(severity_counts),
        "review_labels": dict(label_counts),
        "reviewed": sum(label_counts.values()),
        "unreviewed": len(records) - sum(label_counts.values()),
        "train_ready_corrections": sum(bool(row.get("train_ready")) for row in records),
    }
    return records, summary


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str, separators=(",", ":")) + "\n")


def _priority(row: dict[str, Any]) -> tuple[int, int, str]:
    flags = row.get("auto_flags") or []
    rank = min((_SEVERITY_RANK.get(str(flag.get("severity")), 3) for flag in flags), default=3)
    return rank, -len(flags), str(row.get("decision_id"))


def render_report(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    outcomes = summary.get("outcomes") or {}
    controls = summary.get("controls") or {}
    lines = [
        "# Live decision quality audit",
        "",
        f"Generated: {summary.get('generated_utc')}",
        "",
        "## Corpus",
        "",
        f"- {summary.get('decisions', 0)} decisions from {summary.get('completed_battles', 0)} battles with known outcomes across {summary.get('sessions', 0)} deploy sessions.",
        f"- Finalized battle records: {summary.get('finalized_battles', 0)} (unknown boundaries remain excluded from quality claims).",
        f"- Outcomes: {outcomes.get('win', 0)} wins, {outcomes.get('loss', 0)} losses.",
        f"- Outcomes recovered from timeline records: {summary.get('recovered_outcomes', 0)}.",
        f"- {summary.get('skipped_incomplete_battles', 0)} incomplete battles excluded by default.",
        f"- {summary.get('excluded_battles', 0)} known-contaminated battles excluded by review policy.",
        f"- Reviews: {summary.get('reviewed', 0)} labeled, {summary.get('unreviewed', 0)} awaiting review.",
        f"- Train-ready corrected rows: {summary.get('train_ready_corrections', 0)}. Historical contexts lack exact token/mask payloads; future captures include them.",
        "",
        "## Control-path evidence",
        "",
        f"- Input timeouts: {controls.get('input_timeouts', 0)}.",
        f"- Forced-replacement confirmation timeouts: {controls.get('force_switch_timeouts', 0)}.",
        f"- Forced replacements: {controls.get('forced_switches', 0)}, including {controls.get('row4_switches', 0)} from row 4 and {controls.get('dual_position_left', 0)} dual-replacement Position-left selections.",
        f"- Successful recovery records: {controls.get('recoveries', 0)}.",
        f"- Safely stopped title-screen interruptions: {controls.get('session_interruptions', 0)}.",
        "",
        "## Automatic review queue",
        "",
    ]
    counts = Counter(summary.get("flag_counts") or {})
    if counts:
        for code, count in counts.most_common():
            lines.append(f"- `{code}`: {count}")
    else:
        lines.append("- No automatic review flags.")

    reviewed = [row for row in rows if (row.get("review") or {}).get("label")]
    if reviewed:
        lines.extend(["", "## Seed reviews", ""])
        for row in reviewed:
            review = row["review"]
            corrected = review.get("corrected_actions") or {}
            correction = corrected.get("readable") or json.dumps(corrected, separators=(",", ":"))
            lines.extend(
                [
                    f"- **{review.get('label', '').upper()}** `{row['decision_id']}`",
                    f"  - Chosen: {row.get('readable')}",
                    f"  - Corrected: {correction}",
                    f"  - Rationale: {review.get('rationale')}",
                ]
            )

    queue = [
        row
        for row in sorted(
            rows,
            key=lambda item: (
                0 if item.get("model_input") else 1,
                *_priority(item),
            ),
        )
        if not (row.get("review") or {}).get("label")
        and row.get("model_input")
        and row.get("auto_flags")
    ][:20]
    if queue:
        lines.extend(["", "## Highest-priority unreviewed decisions", ""])
        for row in queue:
            codes = ", ".join(
                f"{flag.get('code')}:{flag.get('severity')}" for flag in row.get("auto_flags") or []
            )
            lines.extend(
                [
                    f"- `{row['decision_id']}` ({row.get('outcome')}) — {codes}",
                    f"  - Board: {row.get('board')}",
                    f"  - Chosen: {row.get('readable')}",
                    f"  - Canonical indices: ca0={row.get('ca0')}, ca1={row.get('ca1')}",
                    f"  - Screenshot: `{row.get('screenshot') or 'not retained'}`",
                ]
            )

    lines.extend(
        [
            "",
            "## Recommended first model experiment",
            "",
            "Prioritize endgame urgency rather than a broad retrain. The clearest errors repeatedly choose setup or healing while the last ally is under immediate KO pressure or an opponent is already in KO range. Collect corrected canonical actions for this queue, then fine-tune with an oversampled hard-example slice while retaining the Regulation MB replay corpus to prevent catastrophic forgetting.",
            "",
            "The queue above is restricted to decisions with exact saved model inputs. Mark a decision `good` or `bad`; for a bad decision, record corrected canonical `ca0`/`ca1`, readable action, and rationale. These corrections become train-ready, while validation examples must remain inspection-only.",
            "",
            "Review labels live in `data/cv/live_decision_annotations.jsonl`. Rebuild with:",
            "",
            "```bash",
            "python -m scripts.build_live_decision_review",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--exclusions", type=Path, default=DEFAULT_EXCLUSIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--dagger-queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--dagger-corrections", type=Path, default=DEFAULT_CORRECTIONS)
    parser.add_argument("--dagger-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--hard-example-fraction", type=float, default=0.1)
    parser.add_argument("--include-incomplete", action="store_true")
    args = parser.parse_args()

    rows, summary = collect_decisions(
        args.root,
        annotations_path=args.annotations,
        exclusions_path=args.exclusions,
        include_incomplete=args.include_incomplete,
    )
    write_jsonl(args.output, rows)
    queue, corrections, dagger_manifest = build_dagger_artifacts(
        rows,
        validation_fraction=args.validation_fraction,
        hard_example_fraction=args.hard_example_fraction,
    )
    write_jsonl(args.dagger_queue, queue)
    write_jsonl(args.dagger_corrections, corrections)
    args.dagger_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.dagger_manifest.write_text(
        json.dumps(dagger_manifest, indent=2), encoding="utf-8"
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(rows, summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Review dataset: {args.output}")
    print(f"Audit report: {args.report}")
    print(f"DAgger manifest: {args.dagger_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
