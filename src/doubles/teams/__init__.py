"""Opponent and role-neutral team pools for current-regulation training."""

from src.doubles.teams.team_corpus import TeamCorpus, TeamCorpusEntry, load_team_corpus
from src.doubles.teams.team_pool import (
    PoolTeambuilder,
    load_opponent_team_builder,
    load_pool_manifest,
)

__all__ = [
    "PoolTeambuilder",
    "TeamCorpus",
    "TeamCorpusEntry",
    "load_opponent_team_builder",
    "load_pool_manifest",
    "load_team_corpus",
]
