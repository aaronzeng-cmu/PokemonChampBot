"""Text rendering of an analysis snapshot.

This is the first view over the analysis, and it doubles as the view-model check
for the eventual native panel: everything the UI needs to show must be reachable
from :class:`~src.battle_helper.results.AnalysisSnapshot` alone, without reaching
back into the engine or the snapshot.

Layout follows the plan's panel order — speed strip, outgoing, incoming and
survival, conditions, candidates, assumptions — so a reader of the text output and
a reader of the panel see the same thing in the same sequence.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .contracts import Provenance, TeamHypothesis
from .results import (
    AnalysisSnapshot,
    IncomingThreatResult,
    MoveDamageResult,
    SpeedView,
    SurvivalEstimate,
)

_KIND_LABELS = {
    "revealed": "seen",
    "candidate_possible": "possible (public set)",
    "meta_possible": "possible (metagame)",
    "scenario": "scenario",
}


def render_header(analysis: AnalysisSnapshot) -> list[str]:
    age = "unknown" if analysis.input_age_ns is None else f"{analysis.input_age_ns / 1e6:.0f} ms"
    lines = [
        f"battle {analysis.battle_id or '?'}  seq {analysis.input_sequence}  "
        f"input age {age}{'  [STALE]' if analysis.stale else ''}",
        f"engine {analysis.engine_version}  dex {analysis.dex_version}  candidates {analysis.candidate_version}",
    ]
    if analysis.blockers:
        lines.append("feed blockers: " + ", ".join(analysis.blockers))
    return lines


def render_speed(view: SpeedView) -> list[str]:
    lines = ["SPEED" + ("  [TRICK ROOM " + (view.trick_room_turns or "?") + "]" if view.trick_room else "")]
    if view.evidence_count:
        if view.posterior_contradiction:
            lines.append(
                f"  posterior: contradictory order evidence; retained all {view.prior_bundle_count} prior bundles"
            )
        elif view.rejected_bundle_ids:
            lines.append(
                f"  posterior: {view.posterior_bundle_count}/{view.prior_bundle_count} bundles remain "
                f"after {view.evidence_count} order observation(s)"
            )
    for profile in view.profiles:
        side = "us " if profile.side == "us" else "opp"
        slot = profile.slot or "-"
        detail = profile.describe()
        if not profile.is_exact and profile.candidate_count > 1:
            detail += f"  (range over {profile.candidate_count} posterior candidate sets)"
        lines.append(f"  {side} {slot}  {detail}")
    if view.relationships:
        lines.append("  order at equal priority:")
        for relationship in view.relationships:
            margin = ""
            if relationship.margin is not None:
                margin = f"  by {abs(relationship.margin)}"
            elif relationship.margin_interval is not None:
                low, high = relationship.margin_interval
                margin = f"  margin {low} to {high}"
            lines.append(f"    {relationship.describe()}{margin}")
    for note in view.notes:
        lines.append(f"  note: {note}")
    return lines


def render_damage_cell(cell: MoveDamageResult, *, indent: str = "    ") -> list[str]:
    lines = [f"{indent}{cell.target_label:<18} {cell.describe()}"]
    detail: list[str] = []
    if cell.ko.possible or cell.ko.guaranteed_across_candidates:
        detail.append(cell.ko.describe())
    # ko.conditions already contains the feasibility caveats plus anything the KO
    # scope added, so rendering it alone avoids repeating them.
    caveats = cell.ko.conditions or cell.feasibility.caveats()
    if caveats:
        detail.append("; ".join(caveats))
    if cell.unsupported:
        detail.append("unsupported: " + ", ".join(cell.unsupported))
    for line in detail:
        lines.append(f"{indent}  - {line}")
    return lines


def render_outgoing(analysis: AnalysisSnapshot) -> list[str]:
    lines = ["OUTGOING DAMAGE"]
    attackers: list[str] = []
    for cell in analysis.outgoing:
        if cell.attacker_id not in attackers:
            attackers.append(cell.attacker_id)
    if not attackers:
        lines.append("  no attacker moves available")
        return lines
    for attacker_id in attackers:
        cells = analysis.outgoing_for(attacker_id)
        lines.append(f"  {cells[0].attacker_label}")
        moves: list[str] = []
        for cell in cells:
            if cell.move_id not in moves:
                moves.append(cell.move_id)
        for move_id in moves:
            move_cells = [cell for cell in cells if cell.move_id == move_id]
            lines.append(f"    {move_cells[0].move_label}")
            for cell in move_cells:
                lines.extend(render_damage_cell(cell, indent="      "))
    return lines


def render_incoming(threats: Sequence[IncomingThreatResult]) -> list[str]:
    lines = ["INCOMING DAMAGE"]
    if not threats:
        lines.append("  no modelled opposing attacks")
        return lines
    for threat in threats:
        label = _KIND_LABELS.get(threat.kind, threat.kind)
        source = f" [{threat.source_label}]" if threat.source_label and not threat.is_revealed else ""
        lines.append(
            f"  {threat.result.attacker_label} {threat.result.move_label} "
            f"-> {threat.result.target_label}  ({label}{source})"
        )
        lines.extend(render_damage_cell(threat.result, indent="      "))
    return lines


def render_survival(estimates: Sequence[SurvivalEstimate]) -> list[str]:
    lines = ["SURVIVAL"]
    if not estimates:
        lines.append("  nothing to assess")
        return lines
    for estimate in estimates:
        hp = estimate.hp.describe() if estimate.hp else "HP unknown"
        lines.append(f"  {estimate.label} at {hp}: {estimate.describe()}")
        if estimate.worst_single_hit_percent is not None:
            lines.append(
                f"      worst single hit {estimate.worst_single_hit_percent:.1f}% "
                f"from {estimate.worst_single_hit_label}"
            )
        if estimate.survives_worst_focused_pair is True:
            lines.append("      survives both opposing attacks even at maximum rolls")
        elif estimate.survives_worst_focused_pair is False:
            lines.append("      both opposing attacks connecting is lethal on every roll")
        for note in estimate.notes:
            lines.append(f"      note: {note}")
    return lines


def render_conditions(analysis: AnalysisSnapshot) -> list[str]:
    lines = ["CONDITIONS"]
    if not analysis.conditions.entries:
        lines.append("  none observed")
        return lines
    for scope, label, timer in analysis.conditions.entries:
        suffix = f"  ({timer})" if timer else ""
        lines.append(f"  [{scope}] {label}{suffix}")
    return lines


def render_hypotheses(hypotheses: Iterable[object]) -> list[str]:
    lines = ["OPPOSING TEAM CANDIDATES"]
    found = False
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, TeamHypothesis):
            continue
        found = True
        marker = "unlisted alternative" if hypothesis.is_unknown_alternative else hypothesis.match_category
        lines.append(f"  #{hypothesis.rank} {hypothesis.source.name or hypothesis.hypothesis_id}  [{marker}]")
        if hypothesis.source.url:
            lines.append(f"      source: {hypothesis.source.url}")
        for reason in hypothesis.match_reasons[:4]:
            lines.append(f"      + {reason}")
        for conflict in hypothesis.contradictions[:3]:
            lines.append(f"      ? {conflict}")
        missing = [note for note in hypothesis.notes if note.startswith("missing:")]
        if missing:
            lines.append("      missing: " + ", ".join(note.split(":", 1)[1] for note in missing[:6]))
    if not found:
        lines.append("  no candidate teams (no preview or empty corpus)")
    return lines


def render_assumptions(analysis: AnalysisSnapshot) -> list[str]:
    lines = ["ASSUMPTIONS"]
    if not analysis.assumptions:
        lines.append("  none recorded")
    for assumption in analysis.assumptions:
        prefix = "!" if assumption.provenance is Provenance.DEFAULT else "-"
        lines.append(f"  {prefix} {assumption.describe()}")
        if assumption.source_url:
            lines.append(f"      {assumption.source_url}")
    if analysis.unsupported:
        lines.append("UNSUPPORTED / GAPS")
        for entry in analysis.unsupported:
            lines.append(f"  - {entry}")
    return lines


def render_timings(analysis: AnalysisSnapshot) -> list[str]:
    if not analysis.timings_ms:
        return []
    parts = [f"{name}={value:.1f}" for name, value in sorted(analysis.timings_ms.items())]
    return ["TIMINGS (ms)  " + "  ".join(parts)]


def render_analysis(analysis: AnalysisSnapshot, *, include_timings: bool = True) -> str:
    """The whole panel as text."""
    blocks = [
        render_header(analysis),
        render_speed(analysis.speed),
        render_outgoing(analysis),
        render_incoming(analysis.incoming),
        render_survival(analysis.survival),
        render_conditions(analysis),
        render_hypotheses(analysis.hypotheses),
        render_assumptions(analysis),
    ]
    if include_timings:
        timings = render_timings(analysis)
        if timings:
            blocks.append(timings)
    return "\n\n".join("\n".join(block) for block in blocks if block)


def render_compact_speed_strip(view: SpeedView) -> str:
    """The small strip meant to sit next to the game viewport."""
    ours = [profile for profile in view.profiles if profile.side == "us"]
    theirs = [profile for profile in view.profiles if profile.side == "them"]
    rows: list[str] = []
    for index in range(max(len(ours), len(theirs))):
        left = ours[index] if index < len(ours) else None
        right = theirs[index] if index < len(theirs) else None
        if left is None or right is None:
            continue
        relationship = next(
            (
                item
                for item in view.relationships
                if item.left_id == left.entity_id and item.right_id == right.entity_id
            ),
            None,
        )
        symbol = {"faster": ">", "slower": "<", "tie": "=", "uncertain": "?", "unavailable": "-"}[
            relationship.verdict if relationship else "unavailable"
        ]
        rows.append(f"{left.describe()}  {symbol}  {right.describe()}")
    prefix = "TR " if view.trick_room else ""
    return prefix + " | ".join(rows)
