"""Separate runtime settings over one shared helper implementation.

Profiles select optional recording work and UI preference namespaces. They do
not select different calculators, data formats, or copies of the helper code.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HelperRuntimeProfile:
    name: str
    label: str
    reader_diagnostics: bool
    settings_application: str


STANDARD_PROFILE = HelperRuntimeProfile(
    "standard", "Battle helper", True, "BattleHelper",
)
LEAN_PROFILE = HelperRuntimeProfile(
    "lean", "Battle helper - Lean", False, "BattleHelperLean",
)
