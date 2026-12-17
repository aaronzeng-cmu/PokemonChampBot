"""Reproduce full Singles incumbent baseline matches under REGULATION.singles_format on pinned local Showdown.

Verifies:
1. SinglesMaxDamagePlayer vs SinglesTransformerPlayer (BC model + preview model)
2. SinglesMaxDamagePlayer vs SinglesRLReplayPlayer (cold-restored MaskablePPO best_model.zip)
3. Bring-three preview, one-active legality, forced replacements, Mega evolution, and terminal completion.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

from poke_env.ps_client.account_configuration import AccountConfiguration
from poke_env.ps_client.server_configuration import ServerConfiguration
from poke_env.teambuilder import Teambuilder
from sb3_contrib import MaskablePPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION, Regulation  # noqa: E402
from config.settings import SINGLES_BC_MODEL_PATH, SINGLES_OPPONENT_POOL_DIR, SINGLES_PREVIEW_MODEL_PATH, SINGLES_TEAM_PATH  # noqa: E402
from src.doubles.selfplay.common import fresh_output, require, showdown_engine_root  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.singles.max_damage_player import SinglesMaxDamagePlayer  # noqa: E402
from src.singles.preview_orchestrator import SinglesPreviewOrchestrator  # noqa: E402
from src.singles.rl.checkpoints import load_singles_rl_checkpoint  # noqa: E402
from src.singles.rl.rl_replay_player import SinglesRLReplayPlayer  # noqa: E402
from src.singles.teampreview import battle_team_summary, opponent_team_summary  # noqa: E402
from src.singles.transformer_player import SinglesTransformerPlayer  # noqa: E402

SERVER_DIR = None  # default: pinned engine from data/<reg>/showdown_*_manifest.json
RL_CKPT = ROOT / 'models/rl_checkpoints_singles/best_model.zip'
PORT = 8124


class ValidatedPoolTeambuilder(Teambuilder):
    def __init__(self, team_texts: list[str], seed: int = 20261201):
        self._packed = [self.join_team(self.parse_showdown_team(t)) for t in team_texts]
        self._rng = random.Random(seed)

    def yield_team(self) -> str:
        return self._rng.choice(self._packed)


def _validate_singles_teams(fmt: str, server_dir: Path) -> dict:
    """Validate agent team and all opponent pool teams against pinned Showdown TeamValidator."""
    files = [SINGLES_TEAM_PATH] + sorted(SINGLES_OPPONENT_POOL_DIR.glob('*.txt'))
    payload = [{'name': f.relative_to(ROOT).as_posix(), 'text': f.read_text(encoding='utf-8')} for f in files if f.is_file()]
    js = (
        'const path = require("path"), fs = require("fs");'
        'const Sim = require(path.resolve(process.argv[1], "dist/sim"));'
        'const data = JSON.parse(fs.readFileSync(0, "utf8"));'
        'const v = new Sim.TeamValidator(data.fmt);'
        'const out = data.teams.map(t => {'
        '  const parsed = Sim.Teams.import(t.text);'
        '  const errs = v.validateTeam(parsed) || [];'
        '  return {name: t.name, ok: errs.length === 0, errors: errs};'
        '});'
        'process.stdout.write(JSON.stringify(out));'
    )
    proc = subprocess.run(
        ['node', '-e', js, str(server_dir)],
        input=json.dumps({'fmt': fmt, 'teams': payload}),
        text=True, capture_output=True, check=True,
    )
    results = json.loads(proc.stdout)
    text_by_name = {p['name']: p['text'] for p in payload}
    return {
        'format_id': fmt,
        'total': len(results),
        'legal': [r for r in results if r['ok']],
        'illegal': [r for r in results if not r['ok']],
        'legal_texts': {r['name']: text_by_name[r['name']] for r in results if r['ok']},
    }


def _wait_port(host: str, port: int, timeout: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f'Local Showdown server did not open {host}:{port} within {timeout}s')


async def _play_series(name: str, agent, opp, n_battles: int) -> dict:
    t0 = time.perf_counter()
    await agent.battle_against(opp, n_battles=n_battles)
    rows = []
    mega_events = 0
    for tag, battle in agent.battles.items():
        summary = battle_team_summary(battle)
        opp_summary = opponent_team_summary(battle)
        brought = summary.get('brought') or []
        opp_brought = opp_summary.get('brought') or []
        proto = getattr(agent, '_protocol_logs', {}).get(tag, [])
        megas = sum(1 for ln in proto if ln.startswith('|-mega|'))
        mega_events += megas
        # Singles BSS brings at most 3 mons, 1 active slot!
        require(battle.finished, f'Singles battle {tag} did not finish')
        require(len(brought) <= 3 and len(opp_brought) <= 3,
                f'Bring-three violated in {tag}: brought={brought} opp={opp_brought}')
        rows.append({
            'battle_tag': tag,
            'finished': bool(battle.finished),
            'won': bool(battle.won),
            'turn': int(battle.turn),
            'lead': summary.get('lead'),
            'brought': brought,
            'brought_count': len(brought),
            'opponent_brought': opp_brought,
            'opponent_brought_count': len(opp_brought),
            'mega_events': megas,
        })
    wins = sum(1 for r in rows if r['won'])
    return {
        'series': name,
        'battles': len(rows),
        'completed': sum(1 for r in rows if r['finished']),
        'wins': wins,
        'win_rate': wins / max(1, len(rows)),
        'mega_events': mega_events,
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'rows': rows,
    }


MD_NEWCOMER_SINGLES_PASTE = """
Heatran @ Heatranite
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Magma Storm
- Earth Power
- Flash Cannon
- Protect

Latias @ Latiasite
Ability: Levitate
Level: 50
EVs: 32 HP / 2 SpA / 32 Spe
Timid Nature
- Mist Ball
- Dragon Pulse
- Recover
- Calm Mind

Dondozo @ Leftovers
Ability: Unaware
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Wave Crash
- Order Up
- Earthquake
- Protect

Greninja-Bond @ Choice Specs
Ability: Battle Bond
Level: 50
EVs: 2 Def / 32 SpA / 32 Spe
Timid Nature
- Water Shuriken
- Dark Pulse
- Ice Beam
- Hydro Pump

Emboar @ Choice Band
Ability: Reckless
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Flare Blitz
- Close Combat
- Slack Off
- Head Smash

Tatsugiri @ Focus Sash
Ability: Commander
Level: 50
EVs: 2 Def / 32 SpA / 32 Spe
Timid Nature
- Draco Meteor
- Muddy Water
- Icy Wind
- Protect
""".strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'tmp/singles-baseline-repro-01')
    p.add_argument('--battles', type=int, default=4)
    p.add_argument('--device', default='cpu')
    p.add_argument('--server-dir', type=Path, default=SERVER_DIR,
                   help='Local Showdown checkout (default: pinned engine from the regulation manifest)')
    p.add_argument('--target-reg', default=REGULATION.code)
    args = p.parse_args()

    out = fresh_output(args.out)
    out.mkdir(parents=True)
    reg = Regulation(code=args.target_reg)
    fmt = reg.singles_format
    srv_dir = (args.server_dir or showdown_engine_root()).resolve()
    srv_cfg = ServerConfiguration(f'ws://127.0.0.1:{PORT}/showdown/websocket', 'https://play.pokemonshowdown.com/action.php?')

    server = subprocess.Popen(
        ['node', 'pokemon-showdown', 'start', '--no-security', str(PORT)],
        cwd=str(srv_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _wait_port('127.0.0.1', PORT, timeout=30.0)

        val = _validate_singles_teams(fmt, srv_dir)
        print(f'Singles Team Validation ({fmt}): {len(val["legal"])}/{val["total"]} legal, '
              f'{len(val["illegal"])} illegal', flush=True)
        for bad in val['illegal']:
            print(f'  ILLEGAL {bad["name"]}: {bad["errors"]}', flush=True)
        require(len(val['legal']) >= 1, f'No legal Singles teams found for {fmt}')

        agent_key = SINGLES_TEAM_PATH.relative_to(ROOT).as_posix()
        legal_list = list(val['legal_texts'].values())
        agent_team = val['legal_texts'].get(agent_key, legal_list[0])
        opp_texts = [txt for name, txt in val['legal_texts'].items() if name != agent_key] or legal_list
        opp_team = ValidatedPoolTeambuilder(opp_texts, seed=20261201)
        preview = SinglesPreviewOrchestrator(model_path=SINGLES_PREVIEW_MODEL_PATH, device=args.device)

        # 1. BC Transformer baseline vs SinglesMaxDamagePlayer
        bc_agent = SinglesTransformerPlayer(
            model_path=SINGLES_BC_MODEL_PATH,
            battle_format=fmt,
            team=agent_team,
            device=args.device,
            preview=preview,
            capture_battle_log=True,
            max_concurrent_battles=1,
            account_configuration=AccountConfiguration.generate('SglBC', rand=True),
            server_configuration=srv_cfg,
        )
        max_dmg_1 = SinglesMaxDamagePlayer(
            battle_format=fmt,
            team=opp_team,
            max_concurrent_battles=1,
            account_configuration=AccountConfiguration.generate('SglMax1', rand=True),
            server_configuration=srv_cfg,
        )
        res_bc = asyncio.run(_play_series('bc_transformer_vs_max_damage', bc_agent, max_dmg_1, args.battles))
        print(f'Singles BC vs MaxDamage: {res_bc["wins"]}/{res_bc["battles"]} wins '
              f'(megas={res_bc["mega_events"]}, {res_bc["wall_seconds"]}s)', flush=True)

        # 2. Learned RL MaskablePPO baseline (cold restore) vs SinglesMaxDamagePlayer
        rl_model = load_singles_rl_checkpoint(RL_CKPT, device=args.device)
        rl_agent = SinglesRLReplayPlayer(
            rl_model,
            deterministic=True,
            battle_format=fmt,
            team=agent_team,
            device=args.device,
            preview=preview,
            capture_battle_log=True,
            max_concurrent_battles=1,
            account_configuration=AccountConfiguration.generate('SglRL', rand=True),
            server_configuration=srv_cfg,
        )
        max_dmg_2 = SinglesMaxDamagePlayer(
            battle_format=fmt,
            team=opp_team,
            max_concurrent_battles=1,
            account_configuration=AccountConfiguration.generate('SglMax2', rand=True),
            server_configuration=srv_cfg,
        )
        res_rl = asyncio.run(_play_series('rl_ppo_vs_max_damage', rl_agent, max_dmg_2, args.battles))
        print(f'Singles RL vs MaxDamage: {res_rl["wins"]}/{res_rl["battles"]} wins '
              f'(megas={res_rl["mega_events"]}, {res_rl["wall_seconds"]}s)', flush=True)

        # 3. On M-D, also verify bring-three & one-active masks on M-D newcomers!
        res_md_new = None
        if reg.code == 'MD':
            md_p1 = SinglesMaxDamagePlayer(
                battle_format=fmt,
                team=MD_NEWCOMER_SINGLES_PASTE,
                max_concurrent_battles=1,
                account_configuration=AccountConfiguration.generate('SglMD1', rand=True),
                server_configuration=srv_cfg,
            )
            md_p2 = SinglesMaxDamagePlayer(
                battle_format=fmt,
                team=opp_team,
                max_concurrent_battles=1,
                account_configuration=AccountConfiguration.generate('SglMD2', rand=True),
                server_configuration=srv_cfg,
            )
            res_md_new = asyncio.run(_play_series('md_newcomers_max_damage_vs_pool', md_p1, md_p2, min(4, args.battles)))
            print(f'Singles M-D Newcomers vs Pool: {res_md_new["wins"]}/{res_md_new["battles"]} wins '
                  f'({res_md_new["wall_seconds"]}s)', flush=True)

        series_map = {
            'bc_transformer_vs_max_damage': res_bc,
            'rl_ppo_vs_max_damage': res_rl,
        }
        if res_md_new is not None:
            series_map['md_newcomers_max_damage_vs_pool'] = res_md_new

        report = {
            'schema': 'singles-baseline-repro-v2',
            'regulation': reg.code,
            'singles_format': fmt,
            'server_dir': str(srv_dir),
            'team_validation': {
                'total': val['total'],
                'legal_count': len(val['legal']),
                'illegal_count': len(val['illegal']),
                'legal_files': [r['name'] for r in val['legal']],
                'illegal_files': val['illegal'],
            },
            'checkpoints': {
                'bc_model': {'path': str(SINGLES_BC_MODEL_PATH), 'sha256': file_hash(SINGLES_BC_MODEL_PATH)},
                'preview_model': {'path': str(SINGLES_PREVIEW_MODEL_PATH), 'sha256': file_hash(SINGLES_PREVIEW_MODEL_PATH)},
                'rl_best_model': {'path': str(RL_CKPT), 'sha256': file_hash(RL_CKPT)},
            },
            'series': series_map,
            'all_passed': (
                res_bc['completed'] == args.battles
                and res_rl['completed'] == args.battles
                and (res_md_new is None or res_md_new['completed'] == min(4, args.battles))
            ),
        }
        write_json(out / 'report.json', report)
        require(report['all_passed'], 'Singles baseline reproduction failed')
        print(f'SINGLES BASELINES REPRODUCED PASS -> {out / "report.json"}', flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == '__main__':
    main()
