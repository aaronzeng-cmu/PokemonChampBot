"""Single switch for the current Pokémon Champions regulation.

Change ``CURRENT_REGULATION`` (and ``CHAMPIONS_FORMAT_YEAR`` if Showdown's
format IDs roll to a new year) to retarget battle and bot development.
``config.settings`` derives format IDs, team/meta paths, and replay dirs from
this module. Live-team, corpus, and policy-registry gates compare against it.

Frozen historical recipes (``config/datasets/reg_mb_*``, old measurement
reports) stay as snapshots. Update those JSON files only when you rerun them.
"""

from __future__ import annotations

from dataclasses import dataclass

# Flip this one value when a new ranked regulation becomes current.
CURRENT_REGULATION = "MD"

# Doubles Showdown IDs include this year: gen9championsvgc{year}reg{code}.
CHAMPIONS_FORMAT_YEAR = 2026


@dataclass(frozen=True)
class Regulation:
    """Identifiers derived from the current regulation code."""

    code: str
    year: int = CHAMPIONS_FORMAT_YEAR

    @property
    def compact(self) -> str:
        """``mc`` from ``MC``."""
        return self.code.lower()

    @property
    def slug(self) -> str:
        """``reg_mc`` — used for data dirs and cache filenames."""
        return f"reg_{self.compact}"

    @property
    def display(self) -> str:
        """Human label such as ``M-C``."""
        code = self.code
        if len(code) == 2 and code.isalpha():
            return f"{code[0]}-{code[1]}"
        return code

    @property
    def doubles_format(self) -> str:
        return f"gen9championsvgc{self.year}reg{self.compact}"

    @property
    def singles_format(self) -> str:
        return f"gen9championsbssreg{self.compact}"

    @property
    def team_filename(self) -> str:
        return f"{self.slug}_team.txt"

    @property
    def switch_roster_dirname(self) -> str:
        return f"{self.slug}_switch_roster"

    @property
    def pikalytics_filename(self) -> str:
        return f"pikalytics_{self.slug}.json"

    @property
    def dex_filename(self) -> str:
        return f"dex_{self.slug}.json"

    @property
    def opponent_csv_filename(self) -> str:
        return f"vgcpastes_{self.compact}.csv"

    @property
    def live_execution_status(self) -> str:
        return f"current_{self.compact}_candidate"

    @property
    def lookahead_estimator_id(self) -> str:
        return f"{self.slug}_base_power_type_visible_hp_belief_v3"

    @property
    def exact_dex_report_key(self) -> str:
        return f"exact_{self.slug}_dex"

    @property
    def legality_key(self) -> str:
        return f"{self.compact}_legality"


def normalize_regulation_code(value: object) -> str:
    """Map ``MC``, ``M-C``, ``reg_mc``, or ``regmc`` to ``MC``."""
    raw = str(value or "").strip().upper().replace("-", "").replace("_", "")
    if raw.startswith("REG"):
        raw = raw[3:]
    return raw


def is_authoritative_regulation(value: object) -> bool:
    return normalize_regulation_code(value) == CURRENT_REGULATION


def path_matches_current_regulation(value: object) -> bool:
    """True when a path or format ID names the current regulation."""
    text = str(value).lower()
    return REGULATION.slug in text or f"reg{REGULATION.compact}" in text


REGULATION = Regulation(code=CURRENT_REGULATION, year=CHAMPIONS_FORMAT_YEAR)
