"""Offline readers for public team and metagame data.

Providers only read local caches. Refreshing them is a separate, explicit step
(``scripts/refresh_battle_helper_data.py``) so that no network call can ever sit
in the path between observing a board and showing its numbers.

Each provider records where its data came from, when, and which population it
describes, because a ladder usage figure, a tournament selection and a published
team are three different things and must not be averaged together.
"""

from .champions_battle_data import (
    ChampionsBattleDataProvider,
    SpeciesBattleData,
    SpreadShare,
    load_champions_battle_data,
)
from .pikalytics import (
    MetaProvider,
    SpeciesMeta,
    load_pikalytics,
)
from .vgcpastes import (
    PublicTeamRecord,
    load_local_public_teams,
)

__all__ = [
    "ChampionsBattleDataProvider",
    "MetaProvider",
    "PublicTeamRecord",
    "SpeciesBattleData",
    "SpeciesMeta",
    "SpreadShare",
    "load_champions_battle_data",
    "load_local_public_teams",
    "load_pikalytics",
]
