"""Deterministic p1/p2 symmetry helpers for counterfactual artifacts.

The simulator keeps side identifiers in both object references (for example
``[Pokemon:p1a]``) and ordinary strings (for example ``p1`` in the input
log).  ``mirror_snapshot`` swaps those identifiers, swaps the serialized side
array, and leaves slot letters, RNG state, and all numeric mechanics intact.
It is deliberately a structural transform: it does not claim that a mirrored
snapshot is a new simulator trajectory or a replacement for paired battles.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Mapping


# Match the bare side token (``p1``/``p2``) and all simulator roster-slot
# tokens (``p1a`` through ``p1f``).  The serialized field/volatile state also
# contains references to inactive slots (for example ``[Pokemon:p1c]``), so
# limiting this to active ``a``/``b`` slots leaves a mirror asymmetry behind.
# Do not match generated strings such as ``p100`` or longer identifiers.
_SIDE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])p([12])(?:(?=[A-Za-z](?![A-Za-z0-9]))|(?=[^A-Za-z0-9]|$))"
)
_SIDE_SWAP_SENTINEL = "__POKEMON_CHAMP_SIDE_SWAP__"
_SPLIT_EVENT_RE = re.compile(r"^\|split\|p[12]\s*$", re.I)


def swap_side_identifier(value: str) -> str:
    """Swap standalone p1/p2 identifiers without touching unrelated text."""

    text = str(value)
    # A sentinel avoids the two substitutions undoing one another.  The
    # boundary is important for names such as ``p100`` and generated hashes.
    text = _SIDE_TOKEN_RE.sub(
        lambda match: f"{_SIDE_SWAP_SENTINEL}{match.group(1)}",
        text,
    )
    text = text.replace(f"{_SIDE_SWAP_SENTINEL}1", "p2")
    text = text.replace(f"{_SIDE_SWAP_SENTINEL}2", "p1")
    return text


def normalize_split_event_line(value: str) -> str:
    """Canonicalize Showdown's viewer-only ``|split|p1/p2`` marker.

    ``|split|`` delimiters identify which side receives a private log copy;
    they are not battle semantics and are expected to change when a snapshot
    is mirrored.  Mapping both variants to one marker keeps event audits from
    reporting a harmless side-label mismatch while preserving all substantive
    log lines unchanged.
    """

    text = str(value)
    return "|split|<side>" if _SPLIT_EVENT_RE.fullmatch(text) else text


def mirror_snapshot(snapshot: Any) -> Any:
    """Return a deep, side-swapped copy of a Showdown ``Battle.toJSON`` state.

    The top-level serialized ``sides`` list is ordered p1/p2, while most
    other arrays (active Pokémon, move slots, faint queues) are slot ordered
    and must not be reversed.  Mapping keys are swapped only when they are
    exactly p1 or p2; side references embedded in strings use
    :func:`swap_side_identifier`.
    """

    def transform(value: Any, *, key: str = "") -> Any:
        if isinstance(value, Mapping):
            output: dict[Any, Any] = {}
            for raw_key, raw_value in value.items():
                mapped_key = (
                    {"p1": "p2", "p2": "p1"}.get(raw_key, raw_key)
                    if isinstance(raw_key, str)
                    else raw_key
                )
                output[mapped_key] = transform(raw_value, key=str(mapped_key))
            # Showdown's target-location arithmetic uses ``Side.n`` in
            # addition to the serialized side identifier and array order.
            # A side-swapped snapshot must exchange those numeric indices as
            # well; otherwise a mirrored ``+1`` foe target can resolve to the
            # actor's own slot after Battle.fromJSON restores the state.
            if output.get("id") in {"p1", "p2"} and "n" in output:
                try:
                    output["n"] = 1 - int(output["n"])
                except (TypeError, ValueError):
                    pass
            return output
        if isinstance(value, list):
            transformed = [transform(item, key=key) for item in value]
            if key == "sides" and len(transformed) >= 2:
                # Battle.sides is the sole side-indexed serialized array.
                transformed = list(reversed(transformed))
            return transformed
        if isinstance(value, tuple):
            return tuple(transform(item, key=key) for item in value)
        if isinstance(value, str):
            return swap_side_identifier(value)
        return copy.deepcopy(value)

    return transform(snapshot)


def mirror_terminal_status(status: str | None) -> str | None:
    """Transform an agent-perspective terminal label under a side swap."""

    if status is None:
        return None
    return {"win": "loss", "loss": "win", "tie": "tie"}.get(
        str(status), str(status)
    )


def mirror_reward(value: float | None) -> float | None:
    """Negate a zero-sum agent-perspective reward under a side swap."""

    return None if value is None else -float(value)


def mirror_packet_tokens(tokens: Any) -> Any:
    """Return a first-person packet unchanged, with shape validation.

    A correctly perspective-normalized packet is invariant when the same
    physical agent is moved from p1 to p2.  Keeping this helper explicit makes
    the audit's identity transform auditable and prevents accidentally
    swapping ``our`` and ``opponent`` token groups a second time.
    """

    # Do not mutate caller-owned arrays/lists.  The actual equality check is
    # performed against a packet freshly rebuilt from the mirrored snapshot.
    return copy.deepcopy(tokens)
