"""Project-wide configuration for Pokémon Champions training and live play.

Regulation identity lives in ``config.regulation`` (``CURRENT_REGULATION``).
This module only derives paths and re-exports the switch.
"""

import os
from pathlib import Path

from .regulation import (
    CURRENT_REGULATION,
    REGULATION,
    is_authoritative_regulation,
    path_matches_current_regulation,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
from .helper_paths import resource_root, standalone, user_root
from .showdown import pinned_showdown_dir


def _load_dotenv() -> None:
    """Load secrets from repo-root .env (gitignored — see .env.example)."""
    if standalone():
        return
    env_file = ROOT_DIR / ".env"
    if not env_file.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_file)
    except ImportError:
        pass


_load_dotenv()

AUTHORITATIVE_REGULATION = CURRENT_REGULATION
TEAM_PATH = ROOT_DIR / "teams" / REGULATION.team_filename
SINGLES_TEAM_PATH = ROOT_DIR / "teams" / "singles_bss_team.txt"
OPPONENT_POOL_DIR = ROOT_DIR / "teams" / "opponents"
OPPONENT_CSV_CACHE = ROOT_DIR / "teams" / "sources" / REGULATION.opponent_csv_filename
USE_OPPONENT_TEAM_POOL = True
# Gradually expand opponent pool during training (file-backed; safe for SubprocVecEnv).
OPPONENT_POOL_CURRICULUM = True
OPPONENT_POOL_START_TEAMS = 10
OPPONENT_POOL_GROW_SIZE = 10
OPPONENT_POOL_GROW_EVERY_STEPS = 100_000
OPPONENT_POOL_MAX_TEAMS = 50
MODELS_DIR = ROOT_DIR / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
LOGS_DIR = ROOT_DIR / "logs" / "tensorboard"
REPLAYS_DIR = ROOT_DIR / "logs" / "replays"

# BC Transformer pipeline (active)
DATA_DIR = ROOT_DIR / "data"
RAW_LOGS_DIR = DATA_DIR / "raw_logs" / REGULATION.slug
PROCESSED_DATA_DIR = DATA_DIR / "processed"
BC_MODEL_PATH = MODELS_DIR / "bc_transformer_latest.pt"
BC_TRAINING_LOG_DIR = ROOT_DIR / "logs" / "bc_training"
BC_EVAL_LOG_DIR = ROOT_DIR / "logs" / "eval"
EVAL_N_BATTLES = 50
BC_DATASET_PATH = PROCESSED_DATA_DIR / "bc_dataset.pt"
PREVIEW_DATASET_PATH = PROCESSED_DATA_DIR / "preview_dataset.pt"
PREVIEW_MODEL_PATH = MODELS_DIR / "preview_model.pt"

# Singles BC pipeline
META_DATA_DIR = DATA_DIR / "meta"
SINGLES_META_DATABASE_PATH = META_DATA_DIR / "singles_meta_database.json"
SINGLES_RAW_LOGS_DIR = DATA_DIR / "raw_logs_singles" / REGULATION.slug
SINGLES_BC_DATASET_PATH = PROCESSED_DATA_DIR / "singles_bc_dataset.pt"
SINGLES_PREVIEW_DATASET_PATH = PROCESSED_DATA_DIR / "singles_preview_dataset.pt"
SINGLES_BC_MODEL_PATH = MODELS_DIR / "singles_bc_transformer_latest.pt"
SINGLES_PREVIEW_MODEL_PATH = MODELS_DIR / "singles_preview_model.pt"
SINGLES_OPPONENT_POOL_DIR = ROOT_DIR / "teams" / "singles_opponents"
USE_SINGLES_OPPONENT_TEAM_POOL = True

BATTLE_FORMAT = REGULATION.doubles_format
SINGLES_BATTLE_FORMAT = REGULATION.singles_format
SINGLES_PIKALYTICS_FORMAT = REGULATION.singles_format


# Maximum number of legal joint orders enumerated by poke-env helpers. The BC
# model itself uses two 107-way heads rather than a flat combo vocabulary.
MAX_COMBOS = 2048

# Shuffle roster block order each battle so all 6 mons can be brought (Showdown
# uses paste slots 1-2 as temporary preview actives only — not fixed OTS leads).
SHUFFLE_TEAM_ORDER = True

# Team preview: policy chooses bring-4 + leads when True (requires observation v2+).
LEARN_TEAM_PREVIEW = True
# Used only when LEARN_TEAM_PREVIEW is False (scripted fallback).
DEFAULT_TEAM_PREVIEW = "/team 3456"

# Meta / planning
META_DIR = ROOT_DIR / "teams" / "meta"
PIKALYTICS_META_PATH = META_DIR / REGULATION.pikalytics_filename
DEX_CACHE_PATH = META_DIR / REGULATION.dex_filename
# Pinned engine from config/simulator/pokemon_showdown.json (vendor/showdown-engine).
# SHOWDOWN_DIR overrides the whole checkout; SHOWDOWN_DATA_DIR only the data folder.
SHOWDOWN_DIR = Path(os.environ.get("SHOWDOWN_DIR") or pinned_showdown_dir())
SHOWDOWN_DATA_DIR = Path(os.environ.get("SHOWDOWN_DATA_DIR") or SHOWDOWN_DIR / "data")

# Battle helper (manual-play companion). Generated caches live under an ignored
# data path; only small fixtures belong in the repository.
BATTLE_HELPER_DIR = DATA_DIR / "battle_helper"
BATTLE_HELPER_DEX_PATH = BATTLE_HELPER_DIR / f"champions_dex_{REGULATION.slug}.json"
BATTLE_HELPER_SINGLES_DEX_PATH = BATTLE_HELPER_DIR / f"champions_dex_singles_{REGULATION.slug}.json"
# In-game Champions usage, including stat-point spread distributions, cached from
# championsbattledata.com. Refreshed only by scripts/fetch_champions_battle_data.py.
BATTLE_HELPER_BATTLE_DATA_PATH = BATTLE_HELPER_DIR / "champions_battle_data_doubles.json"
BATTLE_HELPER_SINGLES_BATTLE_DATA_PATH = BATTLE_HELPER_DIR / "champions_battle_data_singles.json"
CHAMPIONS_BATTLE_DATA_BASE = os.environ.get(
    "CHAMPIONS_BATTLE_DATA_BASE", "https://championsbattledata.com"
)
BATTLE_HELPER_TEAM_INDEX_PATH = BATTLE_HELPER_DIR / f"team_index_{REGULATION.slug}.sqlite"
# Public teams the helper matches opponents' previews against: the Showdown-validated
# competitive corpus for the current regulation (teams/<slug>_competitive, written by
# scripts/fetch_md_competitive_teams.py) when present, else the VGCPastes pool.
_COMPETITIVE_TEAMS_DIR = ROOT_DIR / "teams" / f"{REGULATION.slug}_competitive"
BATTLE_HELPER_PUBLIC_TEAMS_DIR = _COMPETITIVE_TEAMS_DIR if _COMPETITIVE_TEAMS_DIR.is_dir() else OPPONENT_POOL_DIR
BATTLE_HELPER_ENGINE_SCRIPT = ROOT_DIR / "tools" / "champions_engine" / "engine_worker.js"
BATTLE_HELPER_NODE = os.environ.get("BATTLE_HELPER_NODE", "node")
# Provisional budget from the plan: accepted snapshot -> rendered analysis.
BATTLE_HELPER_LATENCY_BUDGET_MS = 250.0
BATTLE_HELPER_ENGINE_TIMEOUT_S = 10.0
BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS = 2_500_000_000

if standalone():
    # Only the helper gets portable paths; source/OCR/training defaults remain
    # compatible. User files are never written into the application bundle.
    BATTLE_HELPER_DIR = resource_root() / "data" / "battle_helper"
    BATTLE_HELPER_DEX_PATH = BATTLE_HELPER_DIR / f"champions_dex_{REGULATION.slug}.json"
    BATTLE_HELPER_SINGLES_DEX_PATH = BATTLE_HELPER_DIR / f"champions_dex_singles_{REGULATION.slug}.json"
    BATTLE_HELPER_BATTLE_DATA_PATH = BATTLE_HELPER_DIR / "champions_battle_data_doubles.json"
    BATTLE_HELPER_SINGLES_BATTLE_DATA_PATH = BATTLE_HELPER_DIR / "champions_battle_data_singles.json"
    BATTLE_HELPER_TEAM_INDEX_PATH = user_root() / "cache" / f"team_index_{REGULATION.slug}.sqlite"
    BATTLE_HELPER_ENGINE_SCRIPT = resource_root() / "tools" / "champions_engine" / "engine_worker.js"
    BATTLE_HELPER_NODE = str(resource_root() / "vendor" / "node.exe")
    SHOWDOWN_DIR = resource_root() / "vendor" / "showdown"
    SHOWDOWN_DATA_DIR = SHOWDOWN_DIR / "data"
    PIKALYTICS_META_PATH = resource_root() / "teams" / "meta" / REGULATION.pikalytics_filename
    OPPONENT_POOL_DIR = resource_root() / "teams" / "opponents"
    BATTLE_HELPER_PUBLIC_TEAMS_DIR = OPPONENT_POOL_DIR
    OPPONENT_CSV_CACHE = resource_root() / "teams" / "sources" / REGULATION.opponent_csv_filename

# DeepSeek macro strategist (API key via .env; empty = heuristic fallback)
# NEVER commit .env — it is gitignored. Copy .env.example to .env locally.
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")
DEEPSEEK_REASONING_EFFORT = os.environ.get("DEEPSEEK_REASONING_EFFORT", "max")
DEEPSEEK_THINKING_ENABLED = os.environ.get("DEEPSEEK_THINKING_ENABLED", "true").lower() in (
    "1",
    "true",
    "yes",
)
MACRO_STRATEGIST_ENABLED = True
MACRO_STRATEGIST_FALLBACK = "heuristic"
