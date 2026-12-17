"""Passive battle helper for manual Pokémon Champions play.

The helper observes, calculates and explains. It never sends input to the game
and must not initialise the action executor: see ``docs/BATTLE_HELPER_PLAN.md``.

Layout
    ``contracts``  provenance-tagged inputs (facts, snapshots, candidates)
    ``results``    the models rendered by the UI or read by a future bot adapter
    ``stats``      Champions stat mathematics and displayed-HP inversion
    ``dex``        pinned Champions dex bundle access
    ``engine``     warm Showdown Champions worker and context construction
    ``speed``      effective Speed, relationships and action order
    ``damage``     roll distributions, KO scope and candidate envelopes
    ``spec``       human-writable offline battle specifications
    ``observation_adapter``  read-only live snapshot sources
    ``service``    orchestration into one :class:`AnalysisSnapshot`
    ``ui``         native PySide6 companion; Qt-free presentation envelope
"""

from .contracts import (
    BattleSnapshot,
    CandidateBundle,
    Fact,
    FactLifetime,
    PokemonState,
    Provenance,
    SetCandidate,
    TeamHypothesis,
)
from .results import AnalysisSnapshot, MoveDamageResult, SpeedView

__all__ = [
    "AnalysisSnapshot",
    "BattleSnapshot",
    "CandidateBundle",
    "Fact",
    "FactLifetime",
    "MoveDamageResult",
    "PokemonState",
    "Provenance",
    "SetCandidate",
    "SpeedView",
    "TeamHypothesis",
]
