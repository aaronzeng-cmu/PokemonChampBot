"""Local / deployable VGC Doubles exhibition battle service backed by pinned Showdown & SQLite.

Design guarantees (see docs/SELFPLAY.md):
- Uses config.regulation.REGULATION (single regulation switch; never hardcodes format IDs).
- Validates every team selection strictly against a curated validated team pool.
- Keeps each side's private Showdown request strictly on its own channel and reveals
  simultaneous orders only after both choices arrive (bot chooses strictly from its own
  ChannelSession without observing the human's pending order).
- Persists active battle state in SQLite for seamless browser refresh/reconnect resume.
- Writes each terminal result EXACTLY ONCE (SQLite PRIMARY KEY + INSERT OR IGNORE).
- Keys every battle & scoreboard entry by (regulation, battle_type, sheet_mode, model_version).
- Reports W-L-D, sample size, bot_wins / adjudicated_human_games, draws, valid forfeits,
  and abandoned disconnects explicitly; excludes automated tests and unresolved disconnects
  from the scored denominator.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import hmac
import html
import json
import logging
from pathlib import Path
import random
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch

from config.regulation import REGULATION
from src.doubles.exhibition.capacity import ExhibitionError, IpLimiter, WaitingLine, rate_limited
from src.doubles.exhibition.dex import ExhibitionDex, LANGUAGES
from src.doubles.selfplay.common import ROOT, require, strict_json
from src.doubles.selfplay.md_channel_session import (
    SLOT_SIZE,
    champions_vgc_action_table,
    champions_vgc_columns,
    open_channel_session,
)
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.replay_html import SHOWDOWN_REPLAY_HTML
from src.doubles.selfplay.slot_v2_search import (
    SearchBridge,
    SearchConfig,
    SlotV2MatrixSearcher,
    Species,
    default_training_point_prior,
)

DEFAULT_W256_MC_CKPT = ROOT / 'cluster_artifacts/w256_10m_seed0/final.pt'
DEFAULT_W256_MD_V1_CKPT = ROOT / 'cluster_artifacts/md_tranche_5m_seed0/final.pt'
DEFAULT_W256_MD_V2_CKPT = ROOT / 'cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt'
DEFAULT_W256_MD_CKPT = ROOT / 'cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt'


def _default_checkpoint() -> tuple[Path, str, str]:
    if REGULATION.code == 'MD' and DEFAULT_W256_MD_CKPT.is_file():
        return (
            DEFAULT_W256_MD_CKPT,
            'md_tranche_v3_5m_spread_prio_seed0_policy',
            'w256 26.2M M-D Self-Play (v3 Spread-Prioritized Tranche)',
        )
    v2_regulation = DEFAULT_W256_MD_V2_CKPT.parent.name.partition('_')[0]
    if v2_regulation == REGULATION.compact and DEFAULT_W256_MD_V2_CKPT.is_file():
        return (
            DEFAULT_W256_MD_V2_CKPT,
            'md_tranche_v2_5m_85md_seed0_policy',
            'w256 21.0M M-D Self-Play (v2 85% M-D Tranche)',
        )
    if REGULATION.code == 'MD' and DEFAULT_W256_MD_V1_CKPT.is_file():
        return (
            DEFAULT_W256_MD_V1_CKPT,
            'md_tranche_5m_seed0_policy',
            'w256 15.7M M-D Self-Play (5.24M M-D Tranche)',
        )
    return (
        DEFAULT_W256_MC_CKPT,
        'w256_10m_seed0_policy',
        f'w256 10.5M Self-Play ({REGULATION.display} Base Policy)',
    )


DEFAULT_W256_CKPT, DEFAULT_MODEL_VERSION, DEFAULT_MODEL_LABEL = _default_checkpoint()


def _default_build_manifest() -> Path:
    reg_dir = ROOT / 'data' / REGULATION.slug
    if reg_dir.is_dir():
        manifests = sorted(reg_dir.glob('showdown_*_manifest.json'))
        if manifests:
            return manifests[-1]
    # Missing manifest: fail when the service starts, not at import time.
    return reg_dir / 'showdown_manifest_missing.json'


def _default_roster_path() -> Path:
    reg_dir = ROOT / 'data' / REGULATION.slug
    for rel in (
        # Frozen 16-team pool, so refreshing the training corpus does not rotate the exhibition's teams.
        f'{REGULATION.compact}_exhibition_pool_v1.json',
        f'{REGULATION.compact}_competitive_teams.json',
        f'{REGULATION.compact}_train_roster_v2.json',
        f'{REGULATION.compact}_train_roster_v1.json',
    ):
        cand = reg_dir / rel
        if cand.is_file():
            return cand
    return reg_dir / f'{REGULATION.compact}_train_roster_v2.json'


DEFAULT_ROSTER_921 = _default_roster_path()
DEFAULT_BUILD_MANIFEST = _default_build_manifest()

# Qualified M-D simultaneous Bayesian matrix-game search config (960-game 60-family OTS gate:
# 57.1% / +49.6 Elo vs v2 greedy, 62.1% / +85.7 Elo vs v2 sampled, 77.5% vs MDJointHeuristic,
# 0% timeouts, 0 rejections, 255 ms p50 / 593 ms p95 single-user GPU latency).
DEFAULT_SEARCH_CONFIG = SearchConfig(
    top_k_row=6,
    top_k_col=6,
    n_worlds=2,
    chance_draws=2,
    worst_case_weight=0.40,
    min_row_prob=0.02,
    min_value_gain=0.01,
    deadline_ms=4000.0,
    fallback_mode='greedy',
)


def _search_model_version(base_version: str) -> str:
    if base_version.endswith('_policy'):
        return base_version[: -len('_policy')] + '_search'
    return f'{base_version}_search'


@dataclass(frozen=True)
class ExhibitionConfig:
    db_path: Path = ROOT / 'data/exhibition/exhibition.sqlite'
    checkpoint_path: Path = DEFAULT_W256_CKPT
    model_version: str = DEFAULT_MODEL_VERSION
    model_label: str = DEFAULT_MODEL_LABEL
    roster_path: Path = DEFAULT_ROSTER_921
    build_manifest_path: Path = DEFAULT_BUILD_MANIFEST
    pool_size: int = 16
    reconnect_grace_seconds: int = 180
    abandon_timeout_seconds: int = 300
    battle_type: str = 'doubles'
    device: str = 'auto'
    enable_search: bool = False
    search_config: SearchConfig = DEFAULT_SEARCH_CONFIG
    torch_threads: int | None = None
    allow_test_controls: bool = False
    admin_token: str | None = None
    max_active_battles: int = 16
    max_search_battles: int = 3
    max_active_per_ip: int = 2
    create_per_ip_per_hour: int = 12
    create_burst_per_ip: int = 3
    actions_per_ip_per_second: int = 5
    max_inflight_requests: int = 32
    queue_max: int = 50
    queue_hold_seconds: int = 30
    ticket_idle_seconds: int = 30
    trust_proxy: bool = False

    def __post_init__(self):
        for key in ('max_active_battles', 'max_active_per_ip', 'create_per_ip_per_hour', 'create_burst_per_ip',
                    'actions_per_ip_per_second', 'max_inflight_requests', 'queue_hold_seconds', 'ticket_idle_seconds'):
            if getattr(self, key) <= 0:
                raise ValueError(f'{key} must be positive')
        if min(self.max_search_battles, self.queue_max) < 0:
            raise ValueError('Search capacity and queue size must be nonnegative')


def _model_state_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode('utf-8'))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _parse_packed_team_summary(bridge: SearchBridge, packed: str, format_id: str) -> list[dict[str, Any]]:
    """Unpack a packed Showdown team via Node or minimal parser into structured mons."""
    # Showdown packed format:
    # name|species|item|ability|moves|nature|evs|gender|ivs|shiny|level|happiness,pokeball,...
    mons = []
    for raw in packed.split(']'):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split('|')
        while len(parts) < 12:
            parts.append('')
        name = parts[0]
        species = parts[1] or name
        item = parts[2]
        ability = parts[3]
        moves = [m for m in parts[4].split(',') if m]
        nature = parts[5] or 'Serious'
        evs_raw = parts[6].split(',') if parts[6] else []
        ev_keys = ['hp', 'atk', 'def', 'spa', 'spd', 'spe']
        evs = {k: int(evs_raw[i]) if i < len(evs_raw) and evs_raw[i].isdigit() else 0 for i, k in enumerate(ev_keys)}
        gender = parts[7]
        level = int(parts[10]) if parts[10].isdigit() else 50
        mons.append({
            'name': name or species,
            'species': species,
            'item': item,
            'ability': ability,
            'moves': moves,
            'nature': nature,
            'evs': evs,
            'gender': gender,
            'level': level,
        })
    return mons


def _runtime_team_from_packed(mons: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert parsed packed-team entries into ReferenceBattle runtime team sets."""
    out = []
    for idx, m in enumerate(mons):
        out.append({
            'name': f'r{idx}',
            'species': m['species'],
            'item': m['item'],
            'ability': m['ability'],
            'moves': list(m['moves']),
            'nature': m['nature'],
            'evs': dict(m['evs']),
            'ivs': {'hp': 31, 'atk': 31, 'def': 31, 'spa': 31, 'spd': 31, 'spe': 31},
            'gender': m['gender'],
            'level': m['level'],
        })
    return out


def _strip_private_for_public_sheet(mons: list[dict[str, Any]], sheet_mode: str) -> list[dict[str, Any]]:
    fields = ('species', 'level', 'species_id', 'types', 'base_stats')
    if sheet_mode == 'ots':
        fields += ('item', 'ability', 'moves', 'item_id', 'ability_id', 'move_ids', 'mega')
    return [{key: mon[key] for key in fields} for mon in mons]


def _extract_choice_string(cmd: str) -> str:
    return cmd[len('/choose '):] if cmd.startswith('/choose ') else cmd


def _parse_legal_ui_options(req: dict[str, Any], pkt_req: dict[str, Any] | None, commands: list[str]) -> dict[str, Any]:
    """Build clean UI option structures from Showdown's player-channel request & legal commands."""
    phase = req['phase']
    if phase == 'terminal' or not req['requires_action']:
        return {'phase': phase, 'requires_action': False, 'commands': []}

    if phase == 'preview':
        return {
            'phase': 'preview',
            'requires_action': True,
            'decision_id': req['decision_id'],
            'bring_count': 4,
            'commands': commands,
            'preview_orders': req.get('preview_orders', []),
        }

    # For move and switch phases, parse each legal joint command into [slot0_cmd, slot1_cmd]
    # so the UI can enforce exact legality slot-by-slot AND offer direct submission.
    joint_options = []
    for idx, cmd in enumerate(commands):
        body = _extract_choice_string(cmd)
        parts = [p.strip() for p in body.split(',')]
        joint_options.append({
            'index': idx,
            'command': cmd,
            'body': body,
            'slots': parts,
            'codes': req['legal_pairs'][idx],
        })

    return {
        'phase': phase,
        'requires_action': True,
        'decision_id': req['decision_id'],
        'active_request': pkt_req,
        'slots': req['slots'],
        'legal_pairs': req['legal_pairs'],
        'joint_options': joint_options,
    }


class ExhibitionService:
    """Thread-safe personal-site VGC exhibition service."""

    def __init__(self, cfg: ExhibitionConfig | None = None, *, clock=time.monotonic):
        t0 = time.perf_counter()
        self.cfg = cfg or ExhibitionConfig()
        self._clock = clock
        self._started = clock()
        self._line = WaitingLine(self.cfg, clock)
        self.limiter = IpLimiter(self.cfg, clock)
        self._score_cache = {}
        self._score_lock = threading.Lock()
        if self.cfg.torch_threads is not None:
            torch.set_num_threads(self.cfg.torch_threads)
        self.regulation = REGULATION.code
        self.format_id = REGULATION.doubles_format
        self.battle_type = self.cfg.battle_type

        require(Path(self.cfg.build_manifest_path).is_file(),
                f'Showdown engine manifest not found: {self.cfg.build_manifest_path}')
        build = strict_json(self.cfg.build_manifest_path)
        er = Path(build['engine_root'])
        self.engine_root = er if er.is_absolute() else (ROOT / er).resolve()

        self.pool = self._load_validated_pool()
        reg_dir = ROOT / 'data' / REGULATION.slug
        dex_candidates = sorted(reg_dir.glob('showdown_dex_*.json'))
        require(bool(dex_candidates), f'No Showdown dex JSON found under {reg_dir}')
        self.dex_path = dex_candidates[-1]
        self.dex = ExhibitionDex(self.dex_path, self.engine_root, self.pool)
        self.pool_by_id = {t['team_id']: t for t in self.pool}

        self.layout = SlotObservation.from_columns(champions_vgc_columns())
        if self.cfg.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = self.cfg.device
        loaded = torch.load(self.cfg.checkpoint_path, weights_only=True, map_location='cpu')
        model_cfg = loaded['config']
        self.layout = self.layout.configured(model_cfg)
        self.model = NativeSlotPolicyV2(
            self.layout,
            champions_vgc_action_table(),
            SLOT_SIZE,
            width=int(model_cfg['width']),
            cond_dim=int(model_cfg['cond_dim']),
        ).to(self.device).eval()
        self.model.load_state_dict(loaded['model'], strict=True)
        self.model_sha256 = _model_state_sha256(self.model)

        self._lock = threading.RLock()
        # All model inference runs on one long-lived thread. The HTTP server starts a new thread per request,
        # and torch keeps per-thread scratch memory that is never returned: calling the model from a fresh
        # thread each turn grew the process by ~30 MB per game (measured 2026-12-10).
        self._infer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='exhibition-infer')
        self._bridge = SearchBridge(self.engine_root)
        self._rooms: dict[str, dict[str, Any]] = {}
        self.search_model_version = _search_model_version(self.cfg.model_version)
        self.default_model_version = (self.search_model_version if self.cfg.enable_search and self.cfg.max_search_battles
                                      else self.cfg.model_version)
        self._searcher: SlotV2MatrixSearcher | None = None
        if self.default_model_version == self.search_model_version:
            self._infer.submit(self._ensure_searcher).result()

        self.cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._recover_orphans()
        self._stop_reaper = threading.Event()
        self._reaper = threading.Thread(target=self._reap_periodically, name='exhibition-reaper', daemon=True)
        self._reaper.start()
        self.cold_start_ms = (time.perf_counter() - t0) * 1000.0

    def _ensure_searcher(self) -> SlotV2MatrixSearcher:
        if self._searcher is not None:
            return self._searcher
        dex_for_species = {
            'species': [
                {
                    'id': sid,
                    'base_species': ''.join(
                        ch for ch in str(info.get('baseSpecies', info.get('name', sid))).lower() if ch.isalnum()
                    ),
                }
                for sid, info in self.dex.raw['species'].items()
            ]
        }
        prior = default_training_point_prior()
        self._searcher = SlotV2MatrixSearcher(
            self.model,
            self.layout,
            None,
            prior,
            Species(dex_for_species),
            self.cfg.search_config,
            device=self.device,
        )
        return self._searcher

    def close(self) -> None:
        self._stop_reaper.set()
        self._reaper.join()
        with self._lock:
            for bid in list(self._rooms):
                try:
                    self._bridge.call({'op': 'close', 'id': bid})
                except Exception:
                    pass
            self._rooms.clear()
            self._bridge.close()
        self._infer.shutdown(wait=True)

    def _reap_periodically(self):
        while not self._stop_reaper.wait(60):
            try:
                self.reap_abandoned()
            except Exception:
                logging.exception('Exhibition inactivity reap failed')

    def _recover_orphans(self):
        with self._connect_db() as conn:
            for row in conn.execute("SELECT * FROM battles WHERE status='active'"):
                self._record_terminal_once(
                    row['battle_id'], sheet_mode=row['sheet_mode'], model_version=row['model_version'],
                    human_team_id=row['human_team_id'], bot_team_id=row['bot_team_id'], is_test=row['is_test'],
                    winner='none', terminal_reason='abandoned_disconnect', turns=row['turns'], replay_log=None,
                    conn=conn, provenance=row,
                )
                # A crash can land between recording a real result and saving the terminal room.
                event = conn.execute('SELECT * FROM terminal_events WHERE battle_id=?', (row['battle_id'],)).fetchone()
                state = json.loads(row['state_json'] or '{}')
                state.update(status='terminal', phase='terminal', winner=event['winner'],
                             terminal_reason=event['terminal_reason'], last_activity_at=event['recorded_at'],
                             ui={'phase': 'terminal', 'requires_action': False, 'commands': []})
                conn.execute("UPDATE battles SET status='terminal', last_activity_at=?, state_json=? WHERE battle_id=?",
                             (event['recorded_at'], json.dumps(state), row['battle_id']))

    def _connect_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.cfg.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA synchronous=NORMAL')
        return conn

    def _init_db(self) -> None:
        with self._connect_db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS battles (
                    battle_id TEXT PRIMARY KEY,
                    player_token TEXT NOT NULL,
                    regulation TEXT NOT NULL,
                    format_id TEXT NOT NULL,
                    battle_type TEXT NOT NULL,
                    sheet_mode TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_sha256 TEXT NOT NULL,
                    human_team_id TEXT NOT NULL,
                    bot_team_id TEXT NOT NULL,
                    is_test INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    turns INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_activity_at REAL NOT NULL,
                    state_json TEXT
                );

                CREATE TABLE IF NOT EXISTS terminal_events (
                    battle_id TEXT PRIMARY KEY,
                    regulation TEXT NOT NULL,
                    format_id TEXT NOT NULL,
                    battle_type TEXT NOT NULL,
                    sheet_mode TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_sha256 TEXT NOT NULL,
                    human_team_id TEXT NOT NULL,
                    bot_team_id TEXT NOT NULL,
                    winner TEXT NOT NULL,
                    terminal_reason TEXT NOT NULL,
                    scored INTEGER NOT NULL,
                    is_test INTEGER NOT NULL,
                    turns INTEGER NOT NULL,
                    recorded_at REAL NOT NULL,
                    replay_log TEXT
                );
                """
            )

    def _load_validated_pool(self) -> list[dict[str, Any]]:
        data = json.loads(self.cfg.roster_path.read_text(encoding='utf-8'))
        if isinstance(data, dict) and isinstance(data.get('teams'), list) and data['teams'] and isinstance(data['teams'][0], dict):
            entries = data['teams']
            step = max(1, len(entries) // self.cfg.pool_size)
            chosen_entries = [entries[i * step] for i in range(min(self.cfg.pool_size, len(entries)))]
            pool = []
            for idx, entry in enumerate(chosen_entries):
                packed = entry['packed_team']
                mons = _parse_packed_team_summary(None, packed, self.format_id)
                tid = f'{REGULATION.slug}-pool-{idx + 1:02d}'
                label = ' / '.join(m['species'] for m in mons[:3]) + ' + ' + ' / '.join(m['species'] for m in mons[3:6])
                tour = entry.get('tournament') or f'{REGULATION.display} Pool'
                pool.append({
                    'team_id': tid,
                    'name': f'{REGULATION.display} Team #{idx + 1:02d} ({tour[:28]})',
                    'summary': label,
                    **{key: entry.get(key) or None for key in ('player', 'tournament', 'pokepaste_url', 'source_url')},
                    'date': (entry.get('date') or '').partition('T')[0] or None,
                    'packed_team': packed,
                    'mons': mons,
                    'runtime_team': _runtime_team_from_packed(mons),
                })
            return pool
        packed_list = data['packed_teams'] if isinstance(data, dict) else data
        # Select deterministic evenly-spaced diverse teams from the validated roster.
        step = max(1, len(packed_list) // self.cfg.pool_size)
        chosen = [packed_list[i * step] for i in range(min(self.cfg.pool_size, len(packed_list)))]
        pool = []
        for idx, packed in enumerate(chosen):
            mons = _parse_packed_team_summary(None, packed, self.format_id)
            tid = f'{REGULATION.slug}-pool-{idx + 1:02d}'
            label = ' / '.join(m['species'] for m in mons[:3]) + ' + ' + ' / '.join(m['species'] for m in mons[3:6])
            pool.append({
                'team_id': tid,
                'name': f'Pool Team #{idx + 1:02d}',
                'summary': label,
                'packed_team': packed,
                'mons': mons,
                'runtime_team': _runtime_team_from_packed(mons),
            })
        return pool

    def public_config(self) -> dict[str, Any]:
        policy_entry = {
            'model_version': self.cfg.model_version,
            'label': self.cfg.model_label,
            'model_sha256': self.model_sha256,
            'default': self.default_model_version == self.cfg.model_version,
            'search_enabled': False,
            'kind': 'standard', 'ots_only': False, 'available': True,
        }
        search_entry = {
            'model_version': self.search_model_version,
            'label': f'{self.cfg.model_label} + OTS Search',
            'model_sha256': self.model_sha256,
            'default': self.default_model_version == self.search_model_version,
            'search_enabled': True,
            'kind': 'expert', 'ots_only': True, 'available': self.cfg.max_search_battles > 0,
        }
        models = [search_entry, policy_entry] if self.cfg.enable_search else [policy_entry, search_entry]
        return {
            'regulation': self.regulation,
            'regulation_display': REGULATION.display,
            'languages': list(LANGUAGES),
            'format_id': self.format_id,
            'battle_type': self.battle_type,
            'sheet_modes': ['ots', 'cts'],
            'models': models,
            'scoring': {
                'reconnect_grace_seconds': self.cfg.reconnect_grace_seconds,
                'abandon_timeout_seconds': self.cfg.abandon_timeout_seconds,
            },
            'disconnect_policy': {
                'reconnect_grace_seconds': self.cfg.reconnect_grace_seconds,
                'abandon_timeout_seconds': self.cfg.abandon_timeout_seconds,
                'rule_text': (
                    f'Refreshing or reconnecting within {self.cfg.reconnect_grace_seconds}s resumes the live battle '
                    f'with no penalty. Battles idle for over {self.cfg.abandon_timeout_seconds}s are marked '
                    f'abandoned_disconnect and excluded from the scored win-rate denominator. Valid forfeits count '
                    f'as adjudicated bot wins and are displayed explicitly. Automated tests are always excluded.'
                ),
            },
            'pool_teams': [
                {
                    'team_id': t['team_id'],
                    'name': t['name'],
                    'summary': t['summary'],
                    **{key: t.get(key) for key in ('player', 'tournament', 'date', 'pokepaste_url', 'source_url')},
                    'mons': self._human_team_sheet(t['mons'], include_nature=True),
                }
                for t in self.pool
            ],
            'cold_start_ms': round(self.cold_start_ms, 1),
        }

    @staticmethod
    def _human_team_sheet(mons, *, include_nature=False):
        sheet = _strip_private_for_public_sheet(mons, 'ots')
        for entry, mon in zip(sheet, mons):
            entry['roster_id'] = mon['roster_id']
            if include_nature:
                entry['nature'] = mon['nature']
        return sheet

    def _bot_choose_from_own_channel(self, room: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Run the bot's decision on the single inference thread (see `_infer`)."""
        return self._infer.submit(self._bot_choose_on_infer_thread, room).result()

    def _bot_choose_on_infer_thread(self, room: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Compute bot's legal choice strictly from bot's private channel (side=1)."""
        t0 = time.perf_counter()
        bid = room['battle_id']
        pkt = self._bridge.call({'op': 'player_channel', 'id': bid, 'side': 1, 'cursor': room['bot_cursor']})
        if room['bot_channel'] is None:
            room['bot_own_team'] = pkt['own_team']
            room['bot_channel'] = open_channel_session(
                self.format_id, masks='joint', username='p2', team=room['bot_own_team'], dex_path=self.dex_path
            )
        if pkt['lines']:
            room['bot_channel'].feed_many(pkt['lines'])
            room['bot_line_history'].extend(pkt['lines'])
        room['bot_cursor'] = pkt['next_cursor']
        room['bot_channel'].feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))

        ch = room['bot_channel']
        req_view = room['views'][1]['request']
        commands = pkt['commands']
        room['bot_turn_idx'] = int(room.get('bot_turn_idx', 0)) + 1

        if room.get('use_search') and room['sheet_mode'] == 'ots':
            searcher = self._ensure_searcher()
            res = searcher.choose(
                self._bridge,
                bid,
                1,
                ch,
                room['bot_line_history'],
                room['bot_own_team'],
                commands,
                req_view['phase'],
                mode=room['sheet_mode'],
                seed=int(room['bot_search_seed']) + room['bot_turn_idx'] * 31 + 1,
                torch_gen=room['bot_gen'],
            )
            room['last_bot_searched'] = bool(res.get('searched'))
            room['last_search_reason'] = res['reason']
            k = int(res['candidate'])
        else:
            room['last_bot_searched'] = False
            obs = self.layout.encode_channel(ch)
            mask = ch.mask.copy()
            indexed = {ch.encode_command(cmd): cmd for cmd in commands}
            common = np.zeros_like(mask)
            common[list(indexed)] = mask[list(indexed)]
            mask_mismatch = not common.any()
            if mask_mismatch:
                # Showdown decides legality: rank its commands rather than failing the human's turn.
                common[list(indexed)] = True

            with torch.inference_mode():
                logs, val = self.model(
                    torch.as_tensor(obs[None, :], device=self.device),
                    torch.as_tensor(common[None, :], device=self.device),
                )
                probs = logs[0].exp()
                act = int(torch.multinomial(probs, 1, generator=room['bot_gen']))
            # ch.choice() only accepts actions inside the channel's own mask.
            cmd = indexed[act] if mask_mismatch else ch.choice(act)
            require(cmd == indexed[act] and cmd in commands, f'Bot choice round-trip mismatch in {bid}')
            k = commands.index(cmd)
        choice = (
            {'decision_id': req_view['decision_id'], 'order': req_view['preview_orders'][k]}
            if req_view['phase'] == 'preview'
            else {'decision_id': req_view['decision_id'], 'codes': req_view['legal_pairs'][k]}
        )
        return choice, (time.perf_counter() - t0) * 1000.0

    def _drain_human_channel(self, room: dict[str, Any]) -> dict[str, Any]:
        """Pull new channel-1 (human-visible) lines and current human request."""
        pkt = self._bridge.call({'op': 'player_channel', 'id': room['battle_id'], 'side': 0, 'cursor': room['human_cursor']})
        if pkt['lines']:
            room['human_log'].extend(pkt['lines'])
            for ln in pkt['lines']:
                if ln.startswith('|turn|'):
                    parts = ln.split('|')
                    if len(parts) >= 3 and parts[2].isdigit():
                        room['turns'] = max(int(room['turns']), int(parts[2]))
        room['human_cursor'] = pkt['next_cursor']
        room['last_human_pkt'] = pkt
        return pkt

    def _serialize_room_state(self, room: dict[str, Any], log_since: int = 0) -> dict[str, Any]:
        """Build the strictly human-visible API state for this battle."""
        human_req = room['views'][0]['request']
        if room['terminal_reason'] == 'preview_cancel':
            human_req = {'phase': 'terminal', 'requires_action': False}
        pkt = room['last_human_pkt'] or {'request': None, 'commands': []}
        ui_options = _parse_legal_ui_options(human_req, pkt.get('request'), pkt.get('commands', []))
        return {
            'battle_id': room['battle_id'],
            'regulation': self.regulation,
            'format_id': self.format_id,
            'battle_type': self.battle_type,
            'sheet_mode': room['sheet_mode'],
            'model_version': room['model_version'],
            'model_kind': 'expert' if room['use_search'] else 'standard',
            'model_sha256': self.model_sha256,
            'human_team_id': room['human_team_id'],
            'bot_team_id': room['bot_team_id'] if room['sheet_mode'] == 'ots' or room['status'] != 'active' else None,
            'is_test': bool(room['is_test']),
            'status': room['status'],
            'phase': human_req['phase'],
            'turn': int(room['turns']),
            'winner': room.get('winner'),
            'terminal_reason': room.get('terminal_reason'),
            'human_team': room['human_team_public'],
            'opponent_sheet': room['opp_team_public'],
            'public_log': room['human_log'][log_since:],
            'log_total': len(room['human_log']),
            'log_offset': log_since,
            'ui': ui_options,
            'last_bot_ms': round(room.get('last_bot_ms', 0.0), 2),
            'created_at': room['created_at'],
            'last_activity_at': room['last_activity_at'],
        }

    def _save_battle_row(self, room: dict[str, Any]) -> None:
        state = self._serialize_room_state(room)
        with self._connect_db() as conn:
            conn.execute(
                """
                INSERT INTO battles (
                    battle_id, player_token, regulation, format_id, battle_type,
                    sheet_mode, model_version, model_sha256, human_team_id, bot_team_id,
                    is_test, status, turns, created_at, last_activity_at, state_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(battle_id) DO UPDATE SET
                    status=excluded.status,
                    turns=excluded.turns,
                    last_activity_at=excluded.last_activity_at,
                    state_json=excluded.state_json
                """,
                (
                    room['battle_id'], room['player_token'], self.regulation, self.format_id, self.battle_type,
                    room['sheet_mode'], room['model_version'], self.model_sha256,
                    room['human_team_id'], room['bot_team_id'], int(bool(room['is_test'])),
                    room['status'], int(room['turns']), room['created_at'], room['last_activity_at'],
                    json.dumps(state, separators=(',', ':')),
                ),
            )

    def _record_terminal_once(
        self,
        battle_id: str,
        *,
        sheet_mode: str,
        model_version: str,
        human_team_id: str,
        bot_team_id: str,
        is_test: bool,
        winner: str,
        terminal_reason: str,
        turns: int,
        replay_log: str | None,
        conn: sqlite3.Connection | None = None,
        provenance: sqlite3.Row | None = None,
    ) -> bool:
        """Idempotently write terminal event EXACTLY ONCE via PRIMARY KEY + INSERT OR IGNORE."""
        scored = int(not is_test and terminal_reason not in ('abandoned_disconnect', 'preview_cancel'))
        now = time.time()
        reg, fmt, bt, sha = ((self.regulation, self.format_id, self.battle_type, self.model_sha256)
                             if provenance is None else
                             (provenance['regulation'], provenance['format_id'], provenance['battle_type'],
                              provenance['model_sha256']))
        with (self._connect_db() if conn is None else nullcontext(conn)) as db:
            cur = db.execute(
                """
                INSERT OR IGNORE INTO terminal_events (
                    battle_id, regulation, format_id, battle_type, sheet_mode,
                    model_version, model_sha256, human_team_id, bot_team_id,
                    winner, terminal_reason, scored, is_test, turns, recorded_at, replay_log
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    battle_id, reg, fmt, bt, sheet_mode,
                    model_version, sha, human_team_id, bot_team_id,
                    winner, terminal_reason, scored, int(bool(is_test)), int(turns), now, replay_log,
                ),
            )
            inserted = cur.rowcount == 1
        if inserted:
            self._score_cache.clear()
            room = self._rooms.get(battle_id)
            if room is not None:
                kind = 'expert' if room['use_search'] else 'standard'
                self._line.durations[kind].append(self._clock() - room['admitted_at'])
                self._line.refresh(self._rooms)
        return inserted

    def create_battle(
        self,
        *,
        human_team_id: str | None = None,
        sheet_mode: str = 'ots',
        model_version: str | None = None,
        bot_team_id: str | None = None,
        is_test: bool = False,
        seed: list[int] | None = None,
        bot_policy_seed: int | None = None,
        admin_token: str | None = None,
        client_ip: str | None = None,
        ticket: str | None = None,
    ) -> dict[str, Any]:
        owner = None if self.is_admin(admin_token) else client_ip
        if owner is not None and ticket is None:
            self.limiter.create(owner)
        with self._lock:
            self._reap_abandoned_locked(time.time())
            used, expert, owners = self._line.refresh(self._rooms)
            if ticket is None:
                options = dict(human_team_id=human_team_id, sheet_mode=sheet_mode, model_version=model_version,
                               bot_team_id=bot_team_id, is_test=is_test, seed=seed, bot_policy_seed=bot_policy_seed)
            else:
                entry = self._line.lookup(ticket)
                if entry.hold_until is None:
                    return self._line.queued(ticket)
                options = entry.options
                owners[entry.owner] -= 1  # The player can claim their own hold.
            mv = self._validate_create(admin_token, **options)
            use_search = mv == self.search_model_version
            if owner is not None and owners[owner] >= self.cfg.max_active_per_ip:
                raise rate_limited(3)
            if ticket is None and (used >= self.cfg.max_active_battles or
                                   (use_search and expert >= self.cfg.max_search_battles)):
                return self._line.enqueue('expert' if use_search else 'standard', options, owner)
            result = self._open_battle(client_ip=client_ip, **dict(options, model_version=mv))
            if ticket is not None:
                del self._line.tickets[ticket]
            return result

    def _validate_create(self, admin_token, *, human_team_id, sheet_mode, model_version,
                         bot_team_id, is_test, seed, bot_policy_seed):
        if any(v is not None and v is not False for v in (is_test, seed, bot_policy_seed, bot_team_id)):
            if not self.test_controls_allowed(admin_token):
                raise ExhibitionError('test_controls_disabled', 'Test controls are disabled')
        if not human_team_id:
            raise ExhibitionError('bad_request', 'Missing team_id')
        if not isinstance(human_team_id, str) or human_team_id not in self.pool_by_id:
            raise ExhibitionError('invalid_team', f'Unknown or unvalidated team_id: {human_team_id}')
        if sheet_mode not in ('ots', 'cts'):
            raise ExhibitionError('invalid_sheet_mode', f'Invalid sheet_mode: {sheet_mode}')
        mv = self.default_model_version if model_version is None else model_version
        allowed_models = {self.cfg.model_version, self.search_model_version}
        if not isinstance(mv, str) or mv not in allowed_models:
            raise ExhibitionError('unknown_model', f'Unknown model_version: {mv}')
        use_search = mv == self.search_model_version
        if use_search and self.cfg.max_search_battles == 0:
            raise ExhibitionError('expert_unavailable', 'Expert is unavailable')
        if use_search and sheet_mode == 'cts':
            raise ExhibitionError('expert_requires_open', 'Expert requires open team sheets')

        if bot_team_id is not None and bot_team_id is not False:
            if not isinstance(bot_team_id, str) or bot_team_id not in self.pool_by_id:
                raise ExhibitionError('invalid_team', f'Unknown or unvalidated bot_team_id: {bot_team_id}')
        if seed is not None and seed is not False and (
            not isinstance(seed, list) or len(seed) != 4 or any(type(x) is not int for x in seed)
        ):
            raise ExhibitionError('bad_request', 'seed must contain four integers')
        if bot_policy_seed is not None and bot_policy_seed is not False and type(bot_policy_seed) is not int:
            raise ExhibitionError('bad_request', 'bot_policy_seed must be an integer')
        return mv

    def _open_battle(self, *, human_team_id, sheet_mode, model_version, bot_team_id, is_test,
                     seed, bot_policy_seed, client_ip):
        human_team = self.pool_by_id[human_team_id]
        if bot_team_id:
            bot_team = self.pool_by_id[bot_team_id]
        else:
            candidates = [t for t in self.pool if t['team_id'] != human_team_id] or self.pool
            bot_team = random.choice(candidates)
        battle_id = f'exh-{uuid.uuid4().hex[:12]}'
        player_token = uuid.uuid4().hex
        rng_seed = seed or [random.randint(1, 65535) for _ in range(4)]
        pol_seed = bot_policy_seed if type(bot_policy_seed) is int else random.randint(1, (1 << 30) - 1)
        now = time.time()
        admitted_at = self._clock()

        try:
            views = self._bridge.call({
                'op': 'reset',
                'id': battle_id,
                'config': {
                    'format_id': self.format_id,
                    'teams': [human_team['runtime_team'], bot_team['runtime_team']],
                    'seed': rng_seed,
                    'information_mode': sheet_mode,
                },
            })['views']

            room = {
                'client_ip': client_ip,
                'admitted_at': admitted_at,
                'battle_id': battle_id,
                'player_token': player_token,
                'sheet_mode': sheet_mode,
                'model_version': model_version,
                'human_team_id': human_team['team_id'],
                'bot_team_id': bot_team['team_id'],
                'human_team_public': self._human_team_sheet(human_team['mons']),
                'opp_team_public': _strip_private_for_public_sheet(bot_team['mons'], sheet_mode),
                'is_test': bool(is_test),
                'status': 'active',
                'turns': 0,
                'winner': None,
                'terminal_reason': None,
                'views': views,
                'human_cursor': 0,
                'human_log': [],
                'last_human_pkt': None,
                'bot_cursor': 0,
                'bot_channel': None,
                'bot_own_team': None,
                'bot_line_history': [],
                'bot_turn_idx': 0,
                'bot_search_seed': pol_seed,
                'use_search': model_version == self.search_model_version,
                'last_bot_searched': False,
                'bot_gen': torch.Generator(device=self.device).manual_seed(pol_seed),
                'last_bot_ms': 0.0,
                'last_decision_id': None,
                'created_at': now,
                'last_activity_at': now,
            }
            self._rooms[battle_id] = room
            self._drain_human_channel(room)
            # Advance automatically if only bot needs to act (e.g. unlikely at turn 0, defensive).
            self._advance_bot_only_turns_locked(room)
            self._save_battle_row(room)
            state = self._serialize_room_state(room)
            return {'player_token': player_token, 'battle': state}
        except Exception:
            self._rooms.pop(battle_id, None)
            self._bridge.call({'op': 'close', 'id': battle_id})
            raise

    def test_controls_allowed(self, admin_token: str | None) -> bool:
        return self.cfg.allow_test_controls or self.is_admin(admin_token)

    def is_admin(self, admin_token: str | None) -> bool:
        return bool(
            self.cfg.admin_token and admin_token and
            hmac.compare_digest(self.cfg.admin_token.encode(), admin_token.encode())
        )

    def queue_status(self, ticket):
        with self._lock:
            self._line.refresh(self._rooms)
            return self._line.status(ticket)

    def cancel_ticket(self, ticket):
        with self._lock:
            self._line.refresh(self._rooms)
            self._line.lookup(ticket)
            del self._line.tickets[ticket]
            self._line.refresh(self._rooms)

    def health(self):
        # Lock-free snapshot: list() copies are atomic under the GIL; counts may be a moment stale.
        active = [r for r in list(self._rooms.values()) if r['status'] == 'active']
        tickets = list(self._line.tickets.values())
        depth = {kind: sum(t.kind == kind and t.hold_until is None for t in tickets) for kind in ('standard', 'expert')}
        return dict(ok=True, regulation=self.regulation, format_id=self.format_id,
                    active_battles=len(active), active_search_battles=sum(r['use_search'] for r in active),
                    max_active_battles=self.cfg.max_active_battles, max_search_battles=self.cfg.max_search_battles,
                    queue_depth=depth, uptime_s=int(self._clock() - self._started))

    def _advance_bot_only_turns_locked(self, room: dict[str, Any]) -> None:
        """If only the bot requires an action (e.g. bot forced switch), advance until human acts or terminal."""
        for _ in range(32):
            views = room['views']
            if all(v['request']['phase'] == 'terminal' for v in views):
                return
            h_need = bool(views[0]['request']['requires_action'])
            b_need = bool(views[1]['request']['requires_action'])
            if h_need or not b_need:
                return
            bot_choice, bot_ms = self._bot_choose_from_own_channel(room)
            room['last_bot_ms'] = bot_ms
            step = self._bridge.call({'op': 'step', 'id': room['battle_id'], 'choices': [None, bot_choice]})
            room['views'] = step['views']
            room['turns'] = int(room['views'][0].get('turn', room['turns']))
            if self._drain_unless_finished(room, step):
                return

    def _drain_unless_finished(self, room: dict[str, Any], step: dict[str, Any]) -> bool:
        """Pull the human's new lines; when the simulator says the game is over, record the result even if
        that pull fails (a bridge hiccup must not turn a finished game into an abandoned one)."""
        if not all(v['request']['phase'] == 'terminal' for v in room['views']):
            self._drain_human_channel(room)
            return False
        try:
            self._drain_human_channel(room)
        except Exception:
            logging.exception('Final channel read failed for %s', room['battle_id'])
        self._finalize_from_rewards_locked(room, step['rewards'])
        return True

    def _collect_replay_and_close(self, battle_id: str) -> str:
        """Fetch the full log and close the simulator room. A failure here must never lose the result."""
        replay_log = ''
        try:
            replay_log = self._bridge.call({'op': 'full_log', 'id': battle_id}).get('log', '') or ''
        except Exception:
            logging.exception('Replay collection failed for %s', battle_id)
        try:
            self._bridge.call({'op': 'close', 'id': battle_id})
        except Exception:
            logging.exception('Simulator close failed for %s', battle_id)
        return replay_log

    def _finalize_from_rewards_locked(self, room: dict[str, Any], rewards: list[float]) -> None:
        r_human, r_bot = float(rewards[0]), float(rewards[1])
        if r_bot > r_human:
            winner, reason = 'bot', 'normal_ko'
        elif r_human > r_bot:
            winner, reason = 'human', 'normal_ko'
        else:
            winner, reason = 'draw', 'draw'
        room['status'] = 'terminal'
        room['winner'] = winner
        room['terminal_reason'] = reason
        room['last_activity_at'] = time.time()
        replay_log = self._collect_replay_and_close(room['battle_id'])
        self._record_terminal_once(
            room['battle_id'],
            sheet_mode=room['sheet_mode'],
            model_version=room['model_version'],
            human_team_id=room['human_team_id'],
            bot_team_id=room['bot_team_id'],
            is_test=room['is_test'],
            winner=winner,
            terminal_reason=reason,
            turns=room['turns'],
            replay_log=replay_log,
        )
        self._save_battle_row(room)

    def _require_token_and_room(self, battle_id: str, player_token: str) -> dict[str, Any] | None:
        with self._connect_db() as conn:
            row = conn.execute(
                'SELECT player_token, status, state_json FROM battles WHERE battle_id = ?', (battle_id,)
            ).fetchone()
        if row is None:
            raise ExhibitionError('battle_not_found', f'Unknown battle_id: {battle_id}', 404)
        if row['player_token'] != player_token:
            raise ExhibitionError('invalid_token', 'Invalid player token', 403)
        return dict(row)

    def _persisted_state(self, row, log_since):
        state = json.loads(row['state_json'])
        if 'model_kind' not in state:
            state['model_kind'] = 'expert' if state['model_version'].endswith('_search') else 'standard'
            for key in ('human_team', 'opponent_sheet'):
                for index, mon in enumerate(state[key]):
                    mon.update(self.dex.mon_fields(mon))
                    if key == 'human_team':
                        mon['roster_id'] = f'r{index}'
        state['log_total'] = len(state['public_log'])
        state['public_log'] = state['public_log'][log_since:]
        state['log_offset'] = log_since
        return state

    def get_battle(self, battle_id: str, player_token: str, log_since: int = 0) -> dict[str, Any]:
        """Refresh-resume endpoint: returns latest human-channel state without leaking bot private info."""
        with self._lock:
            self._reap_abandoned_locked(time.time())
            row = self._require_token_and_room(battle_id, player_token)
            room = self._rooms.get(battle_id)
            if room is not None:
                room['last_activity_at'] = time.time()
                self._save_battle_row(room)
                return self._serialize_room_state(room, log_since)
            # Terminal or persisted state after server reload
            return self._persisted_state(row, log_since)

    def submit_action(
        self,
        battle_id: str,
        player_token: str,
        *,
        decision_id: int | None = None,
        command_index: int | None = None,
        command: str | None = None,
        order: list[int] | None = None,
        log_since: int = 0,
    ) -> dict[str, Any]:
        """Submit human action; compute bot simultaneous action independently; step & persist."""
        with self._lock:
            self._reap_abandoned_locked(time.time())
            row = self._require_token_and_room(battle_id, player_token)
            room = self._rooms.get(battle_id)
            if room is None or room['status'] != 'active':
                return self._persisted_state(row, log_since)

            h_req = room['views'][0]['request']
            if not h_req['requires_action']:
                return self._serialize_room_state(room, log_since)

            # Idempotency check against duplicate retry / double click on previous decision_id
            if decision_id is not None and str(decision_id) != str(h_req['decision_id']):
                if room['last_decision_id'] is not None and str(decision_id) == str(room['last_decision_id']):
                    return self._serialize_room_state(room, log_since)
                raise ExhibitionError('stale_decision', f'Stale decision_id {decision_id}', 409)

            pkt = room['last_human_pkt']
            commands = pkt['commands']
            if order is None and command is None and command_index is None:
                raise ExhibitionError('bad_request', 'Missing action')
            if command is not None and not isinstance(command, str):
                raise ExhibitionError('illegal_action', 'Expected a command string')
            if order is not None and not isinstance(order, list):
                raise ExhibitionError('illegal_action', 'Expected a preview order list')
            if command_index is not None and type(command_index) is not int:
                raise ExhibitionError('illegal_action', 'Expected an integer command_index')
            if h_req['phase'] == 'preview':
                if order is not None:
                    orders = h_req['preview_orders']
                    norm_order = [f'r{x}' if isinstance(x, int) else str(x) for x in order]
                    if norm_order not in orders:
                        raise ExhibitionError('illegal_action', f'Illegal preview order: {order}')
                    k = orders.index(norm_order)
                elif command is not None:
                    norm = command if command.startswith('/choose ') else f'/choose {command}'
                    if norm not in commands and command not in commands:
                        raise ExhibitionError('illegal_action', f'Illegal preview command: {command}')
                    k = commands.index(norm) if norm in commands else commands.index(command)
                elif command_index is not None and 0 <= command_index < len(commands):
                    k = int(command_index)
                else:
                    raise ExhibitionError('illegal_action', 'Preview action requires order, command, or valid command_index')
                human_choice = {'decision_id': h_req['decision_id'], 'order': h_req['preview_orders'][k]}
            else:
                if command is not None:
                    norm = command if command.startswith('/choose ') else f'/choose {command}'
                    if norm in commands:
                        k = commands.index(norm)
                    elif command in commands:
                        k = commands.index(command)
                    else:
                        raise ExhibitionError('illegal_action', f'Illegal command for current request: {command}')
                elif command_index is not None and 0 <= command_index < len(commands):
                    k = int(command_index)
                else:
                    raise ExhibitionError('illegal_action', 'Action requires command or valid command_index')
                human_choice = {'decision_id': h_req['decision_id'], 'codes': h_req['legal_pairs'][k]}

            # Simultaneous order seal: bot computes its choice STRICTLY from bot's private channel
            # BEFORE human_choice is passed to the simulator!
            bot_choice = None
            if room['views'][1]['request']['requires_action']:
                bot_choice, bot_ms = self._bot_choose_from_own_channel(room)
                room['last_bot_ms'] = bot_ms

            step = self._bridge.call({'op': 'step', 'id': battle_id, 'choices': [human_choice, bot_choice]})
            if step['accepted']:
                room['last_decision_id'] = h_req['decision_id']
            retries = 0
            while not step['accepted'] and retries < 4:
                retries += 1
                room['views'] = step['views']
                self._drain_human_channel(room)
                # If human must re-choose, return updated view cleanly; if only bot must re-choose, retry bot.
                if room['views'][0]['request']['requires_action']:
                    room['last_activity_at'] = time.time()
                    self._save_battle_row(room)
                    state = self._serialize_room_state(room, log_since)
                    rejection = step.get('rejection') or {}
                    state['rejection_notice'] = (
                        rejection['error'] if rejection.get('side') == 0 else 'Choice unavailable; please choose again.'
                    )
                    return state
                if room['views'][1]['request']['requires_action']:
                    bot_choice, bot_ms = self._bot_choose_from_own_channel(room)
                    room['last_bot_ms'] = bot_ms
                    step = self._bridge.call({'op': 'step', 'id': battle_id, 'choices': [None, bot_choice]})
                else:
                    break
            room['views'] = step['views']
            room['turns'] = int(room['views'][0].get('turn', room['turns']))
            room['last_activity_at'] = time.time()
            if self._drain_unless_finished(room, step):
                self._rooms.pop(battle_id, None)
                return self._serialize_room_state(room, log_since)

            self._advance_bot_only_turns_locked(room)
            if room['status'] == 'terminal':
                self._rooms.pop(battle_id, None)
            else:
                self._save_battle_row(room)
            return self._serialize_room_state(room, log_since)

    def forfeit_battle(self, battle_id: str, player_token: str, log_since: int = 0,
                       cancel_preview: bool = False) -> dict[str, Any]:
        """Record a valid human forfeit idempotently. With cancel_preview, only an unscored cancellation during
        team preview is allowed: if the battle has already started, nothing is recorded (409)."""
        with self._lock:
            self._reap_abandoned_locked(time.time())
            row = self._require_token_and_room(battle_id, player_token)
            room = self._rooms.get(battle_id)
            if room is None or room['status'] != 'active':
                return self._persisted_state(row, log_since)

            preview = room['views'][0]['request']['phase'] == 'preview'
            if cancel_preview and not preview:
                raise ExhibitionError('stale_decision', 'The battle has already started', 409)
            room['status'] = 'terminal'
            room['winner'] = 'none' if preview else 'bot'
            room['terminal_reason'] = 'preview_cancel' if preview else 'human_forfeit'
            room['last_activity_at'] = time.time()
            message = '|message|Team preview cancelled.' if preview else '|message|Human player forfeited the match.'
            room['human_log'].append(message)
            replay_log = self._collect_replay_and_close(battle_id) + '\n' + message
            if not preview:
                replay_log += '\n|win|Player 2'
            self._record_terminal_once(
                battle_id,
                sheet_mode=room['sheet_mode'],
                model_version=room['model_version'],
                human_team_id=room['human_team_id'],
                bot_team_id=room['bot_team_id'],
                is_test=room['is_test'],
                winner=room['winner'],
                terminal_reason=room['terminal_reason'],
                turns=room['turns'],
                replay_log=replay_log,
            )
            self._save_battle_row(room)
            self._rooms.pop(battle_id, None)
            return self._serialize_room_state(room, log_since)

    def reap_abandoned(self, now: float | None = None) -> int:
        with self._lock:
            return self._reap_abandoned_locked(time.time() if now is None else now)

    def _reap_abandoned_locked(self, now: float) -> int:
        cutoff = now - float(self.cfg.abandon_timeout_seconds)
        reaped = 0
        for bid in list(self._rooms):
            room = self._rooms[bid]
            if room['status'] == 'active' and room['last_activity_at'] < cutoff:
                room['status'] = 'terminal'
                room['winner'] = 'none'
                room['terminal_reason'] = 'abandoned_disconnect'
                room['last_activity_at'] = now
                room['human_log'].append('|message|Battle closed due to inactivity (abandoned_disconnect).')
                replay_log = self._collect_replay_and_close(bid)
                self._record_terminal_once(
                    bid,
                    sheet_mode=room['sheet_mode'],
                    model_version=room['model_version'],
                    human_team_id=room['human_team_id'],
                    bot_team_id=room['bot_team_id'],
                    is_test=room['is_test'],
                    winner='none',
                    terminal_reason='abandoned_disconnect',
                    turns=room['turns'],
                    replay_log=replay_log,
                )
                self._save_battle_row(room)
                self._rooms.pop(bid, None)
                reaped += 1
        return reaped

    def scoreboard(self, *, regulation: str | None = None, battle_type: str | None = None) -> dict[str, Any]:
        """Compute exact reconciled scoreboard from SQLite terminal_events."""
        reg = regulation or self.regulation
        bt = battle_type or self.battle_type
        with self._score_lock:
            key = (reg, bt)
            cached = self._score_cache.get(key)
            if cached and self._clock() < cached[0]:
                return cached[1]
            result = self._scoreboard_from_db(reg, bt)
            # Filter values are supplied by callers. Bound the number of cached variants.
            if key not in self._score_cache and len(self._score_cache) >= 32:
                self._score_cache.pop(next(iter(self._score_cache)))
            self._score_cache[key] = (self._clock() + 3, result)
            return result

    def _scoreboard_from_db(self, reg, bt):
        with self._connect_db() as conn:
            rows = conn.execute(
                """
                SELECT battle_id, regulation, format_id, battle_type, sheet_mode,
                       model_version, model_sha256, winner, terminal_reason, scored, is_test, turns, recorded_at
                FROM terminal_events
                WHERE regulation = ? AND battle_type = ?
                ORDER BY recorded_at DESC
                """,
                (reg, bt),
            ).fetchall()

        def _agg(subset: list[sqlite3.Row]) -> dict[str, Any]:
            adjudicated = [r for r in subset if r['scored'] == 1]
            bot_wins = sum(1 for r in adjudicated if r['winner'] == 'bot')
            bot_losses = sum(1 for r in adjudicated if r['winner'] == 'human')
            draws = sum(1 for r in adjudicated if r['winner'] == 'draw')
            forfeits_human = sum(1 for r in adjudicated if r['terminal_reason'] == 'human_forfeit')
            forfeits_bot = sum(1 for r in adjudicated if r['terminal_reason'] == 'bot_forfeit')
            abandoned = sum(1 for r in subset if r['is_test'] == 0 and r['terminal_reason'] == 'abandoned_disconnect')
            auto_tests = sum(1 for r in subset if r['is_test'] == 1)
            n_adj = len(adjudicated)
            return {
                'bot_wins': bot_wins,
                'bot_losses': bot_losses,
                'draws': draws,
                'adjudicated_human_games': n_adj,
                'bot_win_rate': (bot_wins / n_adj) if n_adj else None,
                'bot_score_rate': ((bot_wins + 0.5 * draws) / n_adj) if n_adj else None,
                'valid_forfeits_human': forfeits_human,
                'valid_forfeits_bot': forfeits_bot,
                'abandoned_disconnects': abandoned,
                'automated_test_games': auto_tests,
                'total_terminal_events': len(subset),
            }

        by_version: dict[tuple[str, str], list[sqlite3.Row]] = {}
        for r in rows:
            by_version.setdefault((r['model_version'], r['sheet_mode']), []).append(r)

        breakdown = [
            {'model_version': mv, 'sheet_mode': sm, **_agg(sub)}
            for (mv, sm), sub in sorted(by_version.items())
        ]
        return {
            'regulation': reg,
            'battle_type': bt,
            'lifetime': _agg(rows),
            'by_version_and_sheet': breakdown,
            'recent_matches': [
                {
                    'battle_id': r['battle_id'],
                    'model_version': r['model_version'],
                    'sheet_mode': r['sheet_mode'],
                    'winner': r['winner'],
                    'terminal_reason': r['terminal_reason'],
                    'scored': bool(r['scored']),
                    'turns': r['turns'],
                    'recorded_at': r['recorded_at'],
                }
                for r in rows[:20]
                if r['is_test'] == 0
            ],
        }

    def render_replay_html(self, battle_id: str) -> str:
        with self._connect_db() as conn:
            row = conn.execute(
                'SELECT * FROM terminal_events WHERE battle_id = ?', (battle_id,)
            ).fetchone()
        if row is None or not row['replay_log']:
            raise ExhibitionError('battle_not_found', f'No terminal replay available for {battle_id}', 404)
        p1_name = 'Visitor'
        p2_name = row['model_version']
        log = (
            row['replay_log']
            .replace('|player|p1|Player 1|', f'|player|p1|{p1_name}|')
            .replace('|player|p2|Player 2|', f'|player|p2|{p2_name}|')
            .replace('|player|p1|p1|', f'|player|p1|{p1_name}|')
            .replace('|player|p2|p2|', f'|player|p2|{p2_name}|')
            .replace('|win|Player 1', f'|win|{p1_name}')
            .replace('|win|Player 2', f'|win|{p2_name}')
            .replace('|win|p1', f'|win|{p1_name}')
            .replace('|win|p2', f'|win|{p2_name}')
        )
        title = f'Exhibition {battle_id}: {p1_name} vs {p2_name} ({row["regulation"]} {row["sheet_mode"].upper()})'
        subtitle = (
            f'Winner: {row["winner"]} · Reason: {row["terminal_reason"]} · Turns: {row["turns"]} · '
            f'Teams: {row["human_team_id"]} vs {row["bot_team_id"]}'
        )
        page = SHOWDOWN_REPLAY_HTML.format(
            title=html.escape(title),
            subtitle=html.escape(subtitle),
            log=log.replace('</script>', '<\\/script>'),
        )
        return page.replace('href="index.html">&larr; Back to Replay Gallery', 'href="/">&larr; Back to the exhibition', 1)
