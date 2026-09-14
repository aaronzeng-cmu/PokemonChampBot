"""Conservative labels for manually played live decisions.

The CV loop can usually observe a move subtitle, but it cannot always recover
the operator's complete joint action.  This module deliberately treats any
missing/ambiguous component as ``partial`` or ``censored`` rather than calling
it an expert match.  In particular, a flinch, confusion self-hit, timeout, or
pre-action faint invalidates an exact label.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from poke_env.data import to_id_str

from src.core.data.roster_profile import roster_species_key
from src.doubles.data.action_space_spec import move_default_target_offset


_INTERRUPTION_KINDS = frozenset(
    {
        "flinch",
        "fully_paralyzed",
        "confusion_self_damage",
        "input_timeout",
        "battle_time_expired",
    }
)

_GLOBAL_INTERRUPTION_KINDS = frozenset({"input_timeout", "battle_time_expired"})
_PIVOT_MOVES = frozenset({
    "partingshot", "uturn", "voltswitch", "flipturn", "batonpass",
    "chillyreception", "teleport", "shedtail",
})


def _event_row(value: Mapping[str, Any] | Any) -> Mapping[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    nested = value.get("event")
    return nested if isinstance(nested, Mapping) else value


def _is_ours(event: Mapping[str, Any]) -> bool:
    # Parser events use ``is_opponent``; an absent flag is not enough evidence
    # to call a line our action.
    return event.get("is_opponent") is False


def _attribute_arrivals(rows: list[Mapping[str, Any]], *, force_switch: bool):
    """Pair only a single observed departure with a single observed arrival.

    Multiple vacant slots do not reveal which slot an arrival fills. Keep that
    ambiguity visible instead of assigning by event order or roster order.
    """
    departures: list[tuple[str, str]] = []
    moves: dict[str, list[Mapping[str, Any]]] = {}
    switches = []
    forced = []
    pivots: dict[int, list[str]] = {}
    for event in rows:
        if not _is_ours(event) or event.get("_applied", True) is False:
            continue
        kind = event.get("type")
        actor = roster_species_key(str(event.get("target") or ""))
        if kind == "move":
            user = roster_species_key(str(event.get("user") or ""))
            moves.setdefault(user, []).append(event)
        elif kind in {"switch_out", "faint"}:
            departures.append((str(kind), actor))
        elif kind == "sent_out":
            targets = [to_id_str(str(value)) for value in (event.get("species") or [])]
            if not force_switch and len(departures) == 1 and len(targets) == 1 and departures[0][1]:
                departure_kind, actor = departures[0]
                actor_moves = moves.get(actor, [])
                if departure_kind == "faint":
                    forced.append({"actor": actor, "target": targets})
                elif len(actor_moves) == 1 and to_id_str(str(
                    actor_moves[0].get("move") or actor_moves[0].get("move_name") or ""
                )) in _PIVOT_MOVES and id(actor_moves[0]) not in pivots:
                    pivots[id(actor_moves[0])] = targets
                else:
                    switches.append({"actor": actor, "target": targets})
            else:
                # A forced-switch decision has no outgoing living actor; in an
                # ordinary decision an unpaired arrival must remain unresolved.
                switches.extend({"actor": "", "target": [target]} for target in targets)
                if not targets:
                    switches.append({"actor": "", "target": []})
            departures.clear()
    return switches, forced, pivots


def classify_manual_action_events(
    events: Iterable[Mapping[str, Any] | Any],
    *,
    expected_species: Iterable[str] = (),
    expected_count: int | None = None,
    force_switch: bool = False,
    board_valid: bool = True,
) -> dict[str, Any]:
    """Classify one manually played decision as exact, partial, or censored.

    ``events`` are in OCR/event-pipeline order.  For an exact move label the
    stream must contain one successful move for every expected actor, no
    interruption, no pre-action faint, and explicit target-completeness
    evidence on every move.  Explicit resolver fields, deterministic
    self/field/spread semantics, and unambiguous resolution subtitles (for
    example Helping Hand's named partner) can supply that evidence.
    """

    rows = [row for value in events if (row := _event_row(value)) is not None]
    expected = [to_id_str(str(species)) for species in expected_species if str(species).strip()]
    expected_ids = {roster_species_key(species): species for species in expected}
    expected_keys = set(expected_ids)

    def actor_id(value: Any) -> str:
        sid = to_id_str(str(value or ""))
        return expected_ids.get(roster_species_key(sid), sid)
    if expected_count is None:
        expected_count = len(expected) or 1
    expected_count = max(1, int(expected_count))

    reasons: list[str] = []
    if not board_valid:
        reasons.append("board_identity_invalid")
    own_moves: list[Mapping[str, Any]] = []
    own_switches: list[Mapping[str, Any]] = []
    own_switch_outs: list[Mapping[str, Any]] = []
    own_mega_users: set[str] = set()
    helping_hand_users = {
        to_id_str(str(event.get("user") or ""))
        for event in rows
        if str(event.get("type") or "") == "flavor"
        and str(event.get("kind") or "") == "helping_hand_target"
        and event.get("is_opponent") is False
    }
    opponent_flinches = [
        event
        for event in rows
        if str(event.get("type") or "") == "flavor"
        and str(event.get("kind") or "") == "flinch"
        and event.get("is_opponent") is True
        and event.get("target")
    ]
    first_own_action = None
    for index, event in enumerate(rows):
        kind = str(event.get("type") or "")
        applied = event.get("_applied", True) is not False
        if _is_ours(event) and applied and kind in {"move", "sent_out", "switch_out"}:
            if first_own_action is None:
                first_own_action = index
            if kind == "move":
                own_moves.append(event)
            elif kind == "sent_out":
                own_switches.append(event)
            elif kind == "switch_out":
                own_switch_outs.append(event)
        if (
            _is_ours(event)
            and applied
            and kind == "mega_evolve"
        ):
            mega_user = to_id_str(str(event.get("target") or event.get("user") or ""))
            if mega_user:
                own_mega_users.add(mega_user)
        if (
            _is_ours(event)
            and not applied
            and kind in {"move", "sent_out", "switch_out"}
        ):
            reasons.append("event_unapplied")
        if kind == "move_failure" and _is_ours(event):
            reasons.append("blocked_move")
        if kind == "flavor":
            interruption = str(event.get("kind") or "")
            if interruption in _GLOBAL_INTERRUPTION_KINDS:
                reasons.append(interruption)
            elif interruption in _INTERRUPTION_KINDS and event.get("is_opponent") is not True:
                # Missing side attribution remains conservatively unsafe, but a
                # known opponent flinch/paralysis/confusion is not an interruption
                # of the operator's selected action.
                target = roster_species_key(str(event.get("target") or ""))
                if not expected_keys or not target or target in expected_keys:
                    reasons.append(interruption)

    # A faint before any observed own action means the requested decision was
    # interrupted or the packet was already stale; never count it as a pass.
    if any(
        str(event.get("type") or "") == "faint"
        and event.get("is_opponent") is not True
        and (
            not expected_keys
            or not str(event.get("target") or "")
            or roster_species_key(str(event.get("target") or "")) in expected_keys
        )
        and (first_own_action is None or index < first_own_action)
        for index, event in enumerate(rows)
    ):
        reasons.append("pre_action_faint")

    switches, forced_replacements, pivot_replacements = _attribute_arrivals(rows, force_switch=force_switch)
    if not own_moves and not switches:
        reasons.append("no_reconstructable_own_action")
        label = "censored"
    elif force_switch:
        # Replacement actions are exact only when every expected replacement is
        # explicitly observed and no interruption occurred.
        arrivals = [roster_species_key(target) for action in switches for target in action["target"]]
        if (len(switches) != expected_count
                or len(set(arrivals)) != expected_count
                or any(not target or target == "unknown" for target in arrivals)):
            reasons.append("incomplete_replacement")
        label = "exact" if not reasons else "partial"
    else:
        # A pivot's arrival belongs to its move. A replacement after a faint
        # belongs to the later replacement choice, not this selected joint action.
        action_count = len(own_moves) + len(switches)
        if action_count != expected_count:
            reasons.append("incomplete_joint_action")
        if expected:
            observed = [roster_species_key(str(event.get("user") or "")) for event in own_moves]
            observed.extend(action["actor"] for action in switches)
            if set(observed) != expected_keys or len(observed) != len(set(observed)):
                reasons.append("actor_identity_unresolved")
        if any(not action["actor"] or not action["target"] for action in switches):
            reasons.append("switch_identity_unresolved")
        for event in own_moves:
            move_name = to_id_str(str(event.get("move") or event.get("move_name") or ""))
            if move_name in _PIVOT_MOVES and id(event) not in pivot_replacements:
                reasons.append("pivot_replacement_unresolved")
            user = to_id_str(str(event.get("user") or ""))
            explicit_target = (
                bool(event.get("target_resolved"))
                or bool(event.get("move_targets"))
                or bool(event.get("target"))
                or bool(event.get("target_pattern"))
            )
            implicit_target = bool(
                move_name and move_default_target_offset(move_name) is not None
            )
            resolution_line = (
                move_name == "helpinghand" and user in helping_hand_users
            ) or (move_name == "fakeout" and bool(opponent_flinches))
            if not (explicit_target or implicit_target or resolution_line):
                reasons.append("target_unresolved")
        label = "exact" if not reasons else "partial"

    # A pre-action faint/timeout with no complete action is censored, not a
    # partial expert label.  This distinction is useful when filtering data.
    if label == "partial" and any(
        reason in {
            "pre_action_faint",
            "input_timeout",
            "battle_time_expired",
            "board_identity_invalid",
        }
        for reason in reasons
    ):
        label = "censored"

    # Stable ordering makes JSONL diffs and review tooling reproducible.
    reasons = sorted(set(reasons))
    actions_reconstructed = [
        {
            "kind": "move",
            "actor": actor_id(event.get("user")),
            "move": to_id_str(str(event.get("move") or event.get("move_name") or "")),
            "target": event.get("target") or event.get("target_pattern"),
            # Keep the audit representation consistent with the label gate:
            # self/field/spread moves have a deterministic target even when
            # Showdown emits no target cell in the subtitle.
            "target_resolved": (
                bool(
                    event.get("target_resolved")
                    or event.get("move_targets")
                    or event.get("target")
                    or event.get("target_pattern")
                )
                or bool(
                    (event.get("move") or event.get("move_name"))
                    and move_default_target_offset(
                        to_id_str(str(event.get("move") or event.get("move_name") or ""))
                    ) is not None
                )
            ),
            **({"replacement": pivot_replacements[id(event)]} if id(event) in pivot_replacements else {}),
        }
        for event in own_moves
    ]
    actions_reconstructed.extend(
        {
            "kind": "switch",
            "actor": actor_id(action["actor"]),
            "target": action["target"],
        }
        for action in switches
    )
    return {
        "label": label,
        "usable_for_expert_match": label == "exact",
        "reasons": reasons,
        "events_seen": len(rows),
        "own_move_count": len(own_moves),
        "own_switch_count": len(own_switches),
        "own_switch_out_count": len(own_switch_outs),
        "voluntary_switch_count": len(switches) if not force_switch else 0,
        "pivot_replacement_count": len(pivot_replacements),
        "forced_replacements": [
            {"actor": actor_id(action["actor"]), "target": action["target"]}
            for action in forced_replacements
        ],
        "mega_users": sorted(own_mega_users),
        "actions_reconstructed": actions_reconstructed,
        "board_valid": bool(board_valid),
        "expected_count": expected_count,
        "force_switch": bool(force_switch),
    }


__all__ = ["classify_manual_action_events"]
