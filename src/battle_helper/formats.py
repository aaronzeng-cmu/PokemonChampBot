"""Format selection for helper inputs with explicit battle identity.

One visible active is not evidence of singles: doubles can temporarily have
only one active. Direct-reader packets currently lack a validated format field.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from config.regulation import REGULATION

DOUBLES = REGULATION.doubles_format
SINGLES = REGULATION.singles_format
SUPPORTED = frozenset({DOUBLES, SINGLES})


def format_from_specs(specs: Sequence[Mapping[str, object]], *, requested: str = "auto") -> str:
    if requested not in {"auto", "doubles", "singles"}:
        raise ValueError(f"Unsupported helper format choice: {requested}")
    declared = {str(spec["format_id"]) for spec in specs if spec.get("format_id")}
    unsupported = declared - SUPPORTED
    if unsupported:
        raise ValueError(f"Unsupported or old battle format: {', '.join(sorted(unsupported))}")
    if len(declared) > 1:
        raise ValueError("A helper replay cannot mix singles and doubles formats")
    selected = SINGLES if requested == "singles" else DOUBLES if requested == "doubles" else None
    if selected and declared and selected not in declared:
        raise ValueError(f"Requested format {selected} conflicts with the input format {next(iter(declared))}")
    return selected or next(iter(declared), DOUBLES)
