"""Local / deployable VGC Doubles exhibition battle service backed by pinned Showdown & SQLite.

Design guarantees (per docs/selfplay/BUILD_PLAN.md §3 & M-D Release Gate Step 4):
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

from dataclasses import dataclass
import hashlib
import html
import json
from pathlib import Path
import random
import sqlite3
import threading
import time
import uuid
from typing import Any

import numpy as np
import torch

from config.regulation import REGULATION
from scripts.selfplay_m6_export_html_replays import SHOWDOWN_REPLAY_HTML
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.actor_search import Species
from src.doubles.selfplay.md_channel_session import (
    SLOT_SIZE,
    champions_vgc_action_table,
    champions_vgc_columns,
    open_channel_session,
)
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.restricted_capability import require
from src.doubles.selfplay.slot_v2_search import (
    SearchBridge,
    SearchConfig,
    SlotV2MatrixSearcher,
    default_training_point_prior,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_W256_MC_CKPT = ROOT / 'cluster_artifacts/w256_10m_seed0/final.pt'
DEFAULT_W256_MD_V1_CKPT = ROOT / 'cluster_artifacts/md_tranche_5m_seed0/final.pt'
DEFAULT_W256_MD_CKPT = ROOT / 'cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt'
DEFAULT_ROSTER_MC = ROOT / 'tmp/m4-goal-slot-v2-engaging-bundle-04/stage/data/roster_921.json'
DEFAULT_BUILD_MANIFEST_MC = ROOT / 'tmp/selfplay-p3ay-build-05/build-manifest.json'


def _default_checkpoint() -> tuple[Path, str, str]:
    if REGULATION.code == 'MD' and DEFAULT_W256_MD_CKPT.is_file():
        return (
            DEFAULT_W256_MD_CKPT,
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
    return DEFAULT_BUILD_MANIFEST_MC


def _default_roster_path() -> Path:
    reg_dir = ROOT / 'data' / REGULATION.slug
    for rel in (
        f'{REGULATION.compact}_competitive_teams.json',
        f'{REGULATION.compact}_train_roster_v2.json',
        f'{REGULATION.compact}_train_roster_v1.json',
    ):
        cand = reg_dir / rel
        if cand.is_file():
            return cand
    return DEFAULT_ROSTER_MC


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
    db_path: Path = ROOT / 'tmp/exhibition/exhibition.sqlite'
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
    if sheet_mode == 'ots':
        return [
            {
                'species': m['species'],
                'item': m['item'],
                'ability': m['ability'],
                'moves': list(m['moves']),
                'level': m['level'],
            }
            for m in mons
        ]
    # CTS: only species & level are visible at team preview!
    return [{'species': m['species'], 'level': m['level']} for m in mons]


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
            'codes': req['legal_pairs'][idx] if 'legal_pairs' in req and idx < len(req['legal_pairs']) else None,
        })

    return {
        'phase': phase,
        'requires_action': True,
        'decision_id': req['decision_id'],
        'active_request': pkt_req,
        'joint_options': joint_options,
    }


class ExhibitionService:
    """Thread-safe personal-site VGC exhibition service."""

    def __init__(self, cfg: ExhibitionConfig | None = None):
        t0 = time.perf_counter()
        self.cfg = cfg or ExhibitionConfig()
        self.regulation = REGULATION.code
        self.format_id = REGULATION.doubles_format
        self.battle_type = self.cfg.battle_type

        build = archive.strict_json(self.cfg.build_manifest_path)
        er = Path(build['engine_root'])
        self.engine_root = er if er.is_absolute() else (ROOT / er).resolve()

        self.pool = self._load_validated_pool()
        self.pool_by_id = {t['team_id']: t for t in self.pool}

        self.layout = SlotObservation.from_columns(champions_vgc_columns())
        if self.cfg.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = self.cfg.device
        loaded = torch.load(self.cfg.checkpoint_path, weights_only=True, map_location='cpu')
        model_cfg = loaded['config']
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
        self._bridge = SearchBridge(self.engine_root)
        self._rooms: dict[str, dict[str, Any]] = {}
        self.search_model_version = _search_model_version(self.cfg.model_version)
        self.default_model_version = self.search_model_version if self.cfg.enable_search else self.cfg.model_version
        self._searcher: SlotV2MatrixSearcher | None = None
        if self.cfg.enable_search:
            self._ensure_searcher()

        self.cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self.cold_start_ms = (time.perf_counter() - t0) * 1000.0

    def _ensure_searcher(self) -> SlotV2MatrixSearcher:
        if self._searcher is not None:
            return self._searcher
        reg_dir = ROOT / 'data' / REGULATION.slug
        dex_candidates = sorted(reg_dir.glob('showdown_dex_*.json')) if reg_dir.is_dir() else []
        require(bool(dex_candidates), f'No Showdown dex JSON found under {reg_dir}')
        dex_raw = json.loads(dex_candidates[-1].read_text(encoding='utf-8'))
        dex_for_species = {
            'species': [
                {
                    'id': sid,
                    'base_species': ''.join(
                        ch for ch in str(info.get('baseSpecies', info.get('name', sid))).lower() if ch.isalnum()
                    ),
                }
                for sid, info in dex_raw['species'].items()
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
        with self._lock:
            for bid in list(self._rooms):
                try:
                    self._bridge.call({'op': 'close', 'id': bid})
                except Exception:
                    pass
            self._rooms.clear()
            self._bridge.close()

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
            'default': not self.cfg.enable_search,
            'search_enabled': False,
        }
        search_entry = {
            'model_version': self.search_model_version,
            'label': f'{self.cfg.model_label} + OTS Search',
            'model_sha256': self.model_sha256,
            'default': bool(self.cfg.enable_search),
            'search_enabled': True,
        }
        models = [search_entry, policy_entry] if self.cfg.enable_search else [policy_entry, search_entry]
        return {
            'regulation': self.regulation,
            'format_id': self.format_id,
            'battle_type': self.battle_type,
            'sheet_modes': ['ots', 'cts'],
            'models': models,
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
                    'mons': [
                        {
                            'species': m['species'],
                            'item': m['item'],
                            'ability': m['ability'],
                            'moves': m['moves'],
                            'nature': m['nature'],
                            'level': m['level'],
                        }
                        for m in t['mons']
                    ],
                }
                for t in self.pool
            ],
            'cold_start_ms': round(self.cold_start_ms, 1),
        }

    def _bot_choose_from_own_channel(self, room: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Compute bot's legal choice strictly from bot's private channel (side=1)."""
        t0 = time.perf_counter()
        bid = room['battle_id']
        pkt = self._bridge.call({'op': 'player_channel', 'id': bid, 'side': 1, 'cursor': room['bot_cursor']})
        if room['bot_channel'] is None:
            room['bot_own_team'] = pkt['own_team']
            room['bot_channel'] = open_channel_session(
                self.format_id, masks='joint', username='p2', team=room['bot_own_team']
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
            k = int(res['candidate'])
        else:
            room['last_bot_searched'] = False
            obs = self.layout.encode(ch.obs, ch.view)
            mask = ch.mask.copy()
            indexed = {ch.encode_command(cmd): cmd for cmd in commands}
            common = np.zeros_like(mask)
            common[list(indexed)] = mask[list(indexed)]
            require(bool(common.any()), f'Bot has no common legal action in {bid}')

            with torch.inference_mode():
                logs, val = self.model(
                    torch.as_tensor(obs[None, :], device=self.device),
                    torch.as_tensor(common[None, :], device=self.device),
                )
                probs = logs[0].exp()
                act = int(torch.multinomial(probs, 1, generator=room['bot_gen']))
            cmd = ch.choice(act)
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

    def _serialize_room_state(self, room: dict[str, Any]) -> dict[str, Any]:
        """Build the strictly human-visible API state for this battle."""
        human_req = room['views'][0]['request']
        pkt = room['last_human_pkt'] or {'request': None, 'commands': []}
        ui_options = _parse_legal_ui_options(human_req, pkt.get('request'), pkt.get('commands', []))
        return {
            'battle_id': room['battle_id'],
            'regulation': self.regulation,
            'format_id': self.format_id,
            'battle_type': self.battle_type,
            'sheet_mode': room['sheet_mode'],
            'model_version': room['model_version'],
            'model_sha256': self.model_sha256,
            'human_team_id': room['human_team_id'],
            'bot_team_id': room['bot_team_id'],
            'is_test': bool(room['is_test']),
            'status': room['status'],
            'phase': human_req['phase'],
            'turn': int(room['turns']),
            'winner': room.get('winner'),
            'terminal_reason': room.get('terminal_reason'),
            'human_team': room['human_team_public'],
            'opponent_sheet': room['opp_team_public'],
            'public_log': list(room['human_log']),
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
    ) -> bool:
        """Idempotently write terminal event EXACTLY ONCE via PRIMARY KEY + INSERT OR IGNORE."""
        scored = 1 if (not is_test and terminal_reason != 'abandoned_disconnect') else 0
        now = time.time()
        with self._connect_db() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO terminal_events (
                    battle_id, regulation, format_id, battle_type, sheet_mode,
                    model_version, model_sha256, human_team_id, bot_team_id,
                    winner, terminal_reason, scored, is_test, turns, recorded_at, replay_log
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    battle_id, self.regulation, self.format_id, self.battle_type, sheet_mode,
                    model_version, self.model_sha256, human_team_id, bot_team_id,
                    winner, terminal_reason, scored, int(bool(is_test)), int(turns), now, replay_log,
                ),
            )
            inserted = cur.rowcount == 1
        return inserted

    def create_battle(
        self,
        *,
        human_team_id: str,
        sheet_mode: str = 'ots',
        model_version: str | None = None,
        bot_team_id: str | None = None,
        is_test: bool = False,
        seed: list[int] | None = None,
        bot_policy_seed: int | None = None,
    ) -> dict[str, Any]:
        """Validate team selection, create a pinned Showdown room, and return initial human view."""
        if human_team_id not in self.pool_by_id:
            raise ValueError(f'Unknown or unvalidated team_id: {human_team_id}')
        if sheet_mode not in ('ots', 'cts'):
            raise ValueError(f'Invalid sheet_mode: {sheet_mode}')
        mv = model_version or self.default_model_version
        allowed_models = {self.cfg.model_version, self.search_model_version}
        if mv not in allowed_models:
            raise ValueError(f'Unknown model_version: {mv}')
        use_search = mv == self.search_model_version

        if bot_team_id is not None:
            if bot_team_id not in self.pool_by_id:
                raise ValueError(f'Unknown or unvalidated bot_team_id: {bot_team_id}')
            bot_team = self.pool_by_id[bot_team_id]
        else:
            candidates = [t for t in self.pool if t['team_id'] != human_team_id] or self.pool
            bot_team = random.choice(candidates)
        human_team = self.pool_by_id[human_team_id]

        battle_id = f'exh-{uuid.uuid4().hex[:12]}'
        player_token = uuid.uuid4().hex
        rng_seed = seed if (seed and len(seed) == 4) else [random.randint(1, 65535) for _ in range(4)]
        pol_seed = int(bot_policy_seed) if bot_policy_seed is not None else random.randint(1, (1 << 30) - 1)
        now = time.time()

        with self._lock:
            self._reap_abandoned_locked(now)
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
                'battle_id': battle_id,
                'player_token': player_token,
                'sheet_mode': sheet_mode,
                'model_version': mv,
                'human_team_id': human_team['team_id'],
                'bot_team_id': bot_team['team_id'],
                'human_team_public': _strip_private_for_public_sheet(human_team['mons'], 'ots'),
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
                'use_search': use_search,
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
            self._drain_human_channel(room)
            if all(v['request']['phase'] == 'terminal' for v in room['views']):
                self._finalize_from_rewards_locked(room, step['rewards'])
                return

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
        log_data = self._bridge.call({'op': 'full_log', 'id': room['battle_id']})
        replay_log = log_data.get('log', '')
        self._bridge.call({'op': 'close', 'id': room['battle_id']})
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
            raise KeyError(f'Unknown battle_id: {battle_id}')
        if row['player_token'] != player_token:
            raise PermissionError('Invalid player token')
        return dict(row)

    def get_battle(self, battle_id: str, player_token: str) -> dict[str, Any]:
        """Refresh-resume endpoint: returns latest human-channel state without leaking bot private info."""
        with self._lock:
            self._reap_abandoned_locked(time.time())
            row = self._require_token_and_room(battle_id, player_token)
            room = self._rooms.get(battle_id)
            if room is not None:
                room['last_activity_at'] = time.time()
                self._save_battle_row(room)
                return self._serialize_room_state(room)
            # Terminal or persisted state after server reload
            return json.loads(row['state_json'])

    def submit_action(
        self,
        battle_id: str,
        player_token: str,
        *,
        decision_id: int | None = None,
        command_index: int | None = None,
        command: str | None = None,
        order: list[int] | None = None,
    ) -> dict[str, Any]:
        """Submit human action; compute bot simultaneous action independently; step & persist."""
        with self._lock:
            self._reap_abandoned_locked(time.time())
            row = self._require_token_and_room(battle_id, player_token)
            room = self._rooms.get(battle_id)
            if room is None or room['status'] != 'active':
                return json.loads(row['state_json'])

            h_req = room['views'][0]['request']
            if not h_req['requires_action']:
                return self._serialize_room_state(room)

            # Idempotency check against duplicate retry / double click on previous decision_id
            if decision_id is not None and str(decision_id) != str(h_req['decision_id']):
                if str(decision_id) == str(room.get('last_decision_id')):
                    return self._serialize_room_state(room)
                raise ValueError(f'Stale decision_id {decision_id}; expected {h_req["decision_id"]}')

            pkt = room['last_human_pkt']
            commands = pkt['commands']
            if h_req['phase'] == 'preview':
                if order is not None:
                    orders = h_req['preview_orders']
                    norm_order = [f'r{x}' if isinstance(x, int) else str(x) for x in order]
                    if norm_order not in orders:
                        raise ValueError(f'Illegal preview order: {order}')
                    k = orders.index(norm_order)
                elif command is not None:
                    norm = command if command.startswith('/choose ') else f'/choose {command}'
                    if norm not in commands and command not in commands:
                        raise ValueError(f'Illegal preview command: {command}')
                    k = commands.index(norm) if norm in commands else commands.index(command)
                elif command_index is not None and 0 <= command_index < len(commands):
                    k = int(command_index)
                else:
                    raise ValueError('Preview action requires order, command, or valid command_index')
                human_choice = {'decision_id': h_req['decision_id'], 'order': h_req['preview_orders'][k]}
            else:
                if command is not None:
                    norm = command if command.startswith('/choose ') else f'/choose {command}'
                    if norm in commands:
                        k = commands.index(norm)
                    elif command in commands:
                        k = commands.index(command)
                    else:
                        raise ValueError(f'Illegal command for current request: {command}')
                elif command_index is not None and 0 <= command_index < len(commands):
                    k = int(command_index)
                else:
                    raise ValueError('Action requires command or valid command_index')
                human_choice = {'decision_id': h_req['decision_id'], 'codes': h_req['legal_pairs'][k]}

            # Simultaneous order seal: bot computes its choice STRICTLY from bot's private channel
            # BEFORE human_choice is passed to the simulator!
            bot_choice = None
            if room['views'][1]['request']['requires_action']:
                bot_choice, bot_ms = self._bot_choose_from_own_channel(room)
                room['last_bot_ms'] = bot_ms

            room['last_decision_id'] = h_req['decision_id']
            step = self._bridge.call({'op': 'step', 'id': battle_id, 'choices': [human_choice, bot_choice]})
            retries = 0
            while not step['accepted'] and retries < 4:
                retries += 1
                room['views'] = step['views']
                self._drain_human_channel(room)
                # If human must re-choose, return updated view cleanly; if only bot must re-choose, retry bot.
                if room['views'][0]['request']['requires_action']:
                    room['last_activity_at'] = time.time()
                    self._save_battle_row(room)
                    state = self._serialize_room_state(room)
                    state['rejection_notice'] = str(step.get('rejection', 'Choice unavailable; please choose again.'))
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
            self._drain_human_channel(room)

            if all(v['request']['phase'] == 'terminal' for v in room['views']):
                self._finalize_from_rewards_locked(room, step['rewards'])
                self._rooms.pop(battle_id, None)
                return self._serialize_room_state(room)

            self._advance_bot_only_turns_locked(room)
            if room['status'] == 'terminal':
                self._rooms.pop(battle_id, None)
            else:
                self._save_battle_row(room)
            return self._serialize_room_state(room)

    def forfeit_battle(self, battle_id: str, player_token: str) -> dict[str, Any]:
        """Record a valid human forfeit idempotently."""
        with self._lock:
            row = self._require_token_and_room(battle_id, player_token)
            room = self._rooms.get(battle_id)
            if room is None or room['status'] != 'active':
                return json.loads(row['state_json'])

            room['status'] = 'terminal'
            room['winner'] = 'bot'
            room['terminal_reason'] = 'human_forfeit'
            room['last_activity_at'] = time.time()
            room['human_log'].append('|message|Human player forfeited the match.')
            log_data = self._bridge.call({'op': 'full_log', 'id': battle_id})
            replay_log = (log_data.get('log', '') or '') + '\n|message|Human player forfeited.\n|win|Player 2'
            self._bridge.call({'op': 'close', 'id': battle_id})
            self._record_terminal_once(
                battle_id,
                sheet_mode=room['sheet_mode'],
                model_version=room['model_version'],
                human_team_id=room['human_team_id'],
                bot_team_id=room['bot_team_id'],
                is_test=room['is_test'],
                winner='bot',
                terminal_reason='human_forfeit',
                turns=room['turns'],
                replay_log=replay_log,
            )
            self._save_battle_row(room)
            self._rooms.pop(battle_id, None)
            return self._serialize_room_state(room)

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
                try:
                    log_data = self._bridge.call({'op': 'full_log', 'id': bid})
                    replay_log = log_data.get('log', '')
                    self._bridge.call({'op': 'close', 'id': bid})
                except Exception:
                    replay_log = ''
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
            raise KeyError(f'No terminal replay available for {battle_id}')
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
        return SHOWDOWN_REPLAY_HTML.format(
            title=html.escape(title),
            subtitle=html.escape(subtitle),
            log=log.replace('</script>', '<\\/script>'),
        )
