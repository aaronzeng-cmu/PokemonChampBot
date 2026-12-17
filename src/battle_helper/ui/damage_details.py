"""Pure inspection of engine-returned rolls; never estimates critical damage."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from ..results import CandidateDamage, MoveDamageResult, RollDistribution

HitMode = Literal["normal", "critical"]


@dataclass(frozen=True)
class RollDetail:
    primary: str
    lines: tuple[str, ...]


def _distribution(candidate: CandidateDamage, mode: HitMode) -> RollDistribution | None:
    return candidate.crit_distribution if mode == "critical" else candidate.distribution


def _status(result: MoveDamageResult, candidate: CandidateDamage | None, mode: HitMode) -> str:
    if result.status_move:
        return "Status move; no damage rolls"
    if result.feasibility.immune or (candidate is not None and candidate.immune):
        return f"No effect · {result.feasibility.immune_reason or 'immune'}"
    if result.unsupported:
        return f"Unavailable · {result.unsupported[0]}"
    if "multihit_single_hit_rolls" in (*result.notes, *(candidate.notes if candidate else ())):
        return "Multi-hit move: these rolls describe one hit; total move damage is not modeled."
    distribution = _distribution(candidate, mode) if candidate else None
    if distribution is None or not distribution.rolls:
        return "Critical damage unavailable" if mode == "critical" else "Normal damage unavailable"
    return ""


def _range(distribution: RollDistribution) -> str:
    low, high = distribution.percent_range
    return f"{distribution.low}–{distribution.high} HP ({low:.1f}–{high:.1f}%)"


def inspect_rolls(result: MoveDamageResult, mode: HitMode = "normal") -> RollDetail:
    if mode not in ("normal", "critical"):
        raise ValueError("Unknown damage detail mode")
    selected = result.selected
    label = "Critical" if mode == "critical" else "Normal"
    lines = []
    for compared_mode, compared_label in (("normal", "Normal"), ("critical", "Critical")):
        status = _status(result, selected, compared_mode)
        summary = status or _range(_distribution(selected, compared_mode))
        lines.append(f"{compared_label}: {summary}")
    lines.extend((f"Detail mode: {label} hit", "Main grid remains normal-hit damage."))
    status = _status(result, selected, mode)
    if status:
        return RollDetail(f"{label}: {status}", tuple(lines))
    distribution = _distribution(selected, mode)
    assert distribution is not None and selected is not None
    lines.append("Selected candidate rolls only; candidate weights are not applied.")
    lines.append(f"Rolls (HP × count): {', '.join(f'{roll} × {count}' for roll, count in sorted(Counter(distribution.rolls).items()))}")
    lines.append(f"Roll count: {len(distribution.rolls)}")
    if selected.target_hp is None:
        lines.append("Remaining HP unknown; KO roll counts unavailable.")
    else:
        hp = selected.target_hp
        lines.append(f"Candidate HP interval: {hp.low}–{hp.high} / {hp.max_hp}")
        bounds = (("Worst case", hp.high), ("Best case", hp.low)) if hp.low != hp.high else (("Exact HP", hp.low),)
        for bound, threshold in bounds:
            count, total = distribution.ko_roll_count(threshold), len(distribution.rolls)
            lines.append(f"{bound} KO rolls at {threshold} HP: {count}/{total} ({100 * count / total:.1f}%)")
        lines.append("KO roll fractions assume the move connects and a critical hit occurs; they are not critical-hit probabilities."
                     if mode == "critical" else "KO roll fractions assume the move connects and is not a critical hit.")
        if result.feasibility.survival_modifiers or result.feasibility.substitute_present or result.feasibility.unmodeled_intercepts:
            lines.append("KO counts compare damage with HP; survival or interception effects may prevent a KO.")
    ranges = []
    for candidate in result.candidates:
        if candidate.immune:
            # Immunity is a known zero, not a fabricated one-roll distribution.
            ranges.append((0.0, 0.0))
        elif not _status(result, candidate, mode):
            ranges.append(_distribution(candidate, mode).percent_range)
    if len(result.candidates) > 1:
        if ranges:
            low = min(bounds[0] for bounds in ranges)
            high = max(bounds[1] for bounds in ranges)
            lines.append(f"Across modeled candidates ({len(ranges)}/{len(result.candidates)} available): {low:.1f}–{high:.1f}%")
        if any(candidate.immune for candidate in result.candidates):
            lines.append("Immune candidates contribute zero damage to this range.")
        lines.append("This envelope is a range, not a KO probability.")
    if result.ko.unknown_alternative_retained:
        lines.append("Unlisted sets are not excluded.")
    return RollDetail(f"{label}: {_range(distribution)}", tuple(lines))
