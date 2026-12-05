"""Regulation M-D Release Gate Step 1: Freeze M-C baseline & stage candidate M-D manifest.

Preserves M-C's engine pin, Pikapro version and actual preset rules, Dex, roster/family manifests,
observation columns, action table, w256 & w128 weights, and deterministic CTS/OTS reference traces.
Derives candidate M-D identifiers via `Regulation(code='MD')` (zero hardcoded format IDs) and
records a read-only readiness probe of both Showdown and Pikapro presets.
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import CURRENT_REGULATION, REGULATION, Regulation  # noqa: E402
from scripts.selfplay_cluster_eval import load_cluster_model  # noqa: E402
from scripts.selfplay_native_teacher import _index, settings  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, WHEEL_SHA256, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.slot_v2_search import SearchBridge  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402


SHOWDOWN_PROBE_JS = r"""
const path = require("path");
const root = path.resolve(process.argv[1]);
const fmtIds = JSON.parse(process.argv[2]);
const Sim = require(path.join(root, "dist/sim"));
const out = {};
for (const id of fmtIds) {
  const f = Sim.Dex.formats.get(id);
  out[id] = {
    exists: Boolean(f && f.exists),
    name: f?.name || null,
    mod: f?.mod || null,
    gameType: f?.gameType || null,
    ruleset: f?.ruleset || [],
    banlist: f?.banlist || [],
  };
}
const championsFormats = Sim.Dex.formats.all()
  .filter(f => (f.id || "").includes("champions"))
  .map(f => ({id: f.id, name: f.name, gameType: f.gameType, mod: f.mod}));
process.stdout.write(JSON.stringify({queried: out, all_champions_formats: championsFormats}) + "\n");
"""


def probe_showdown_formats(engine_root: Path, format_ids: list[str]) -> dict:
    node = shutil.which('node')
    require(node is not None, 'Node runtime unavailable')
    proc = subprocess.run(
        [node, '-e', SHOWDOWN_PROBE_JS, str(engine_root.resolve()), json.dumps(format_ids)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout.strip())


def probe_pikapro_presets(pk) -> dict:
    """Confirm the exact rules `championsvgc` and `championsbss` execute in pikapro==0.2.0."""
    formats_list = list(pk.formats()) if callable(getattr(pk, 'formats', None)) else []
    # Probe whether announced M-D newcomers (Heatran, Dondozo, Tatsugiri) are accepted by pikapro's preset validator
    test_mon_sets = {
        'heatran_m_d': 'Heatran||Leftovers|Flash Fire|Heat Wave,Earth Power,Flash Cannon,Protect|Modest|252,,,252,,4|||||',
        'dondozo_m_d': 'Dondozo||Leftovers|Unaware|Wave Crash,Order Up,Protect,Earthquake|Adamant|252,252,,,,4|||||',
        'tatsugiri_m_d': 'Tatsugiri||Focus Sash|Commander|Draco Meteor,Muddy Water,Icy Wind,Protect|Timid|4,,,252,,252|||||',
        'incineroar_m_c': 'Incineroar||Sitrus Berry|Intimidate|Fake Out,Flare Blitz,Parting Shot,Knock Off|Careful|252,4,100,,148,4|||||',
    }
    val_results = {}
    for preset in ('championsvgc', 'championsbss'):
        res_p = {}
        for label, packed_mon in test_mon_sets.items():
            # Build a 6-mon valid-length team using 1 test mon + 5 Incineroar-like? Use distinct species for Species Clause!
            base5 = [
                'Incineroar||Sitrus Berry|Intimidate|Fake Out,Flare Blitz,Parting Shot,Knock Off|Careful||||||',
                'Garchomp||Clear Amulet|Rough Skin|Dragon Claw,Stomping Tantrum,Protect,Swords Dance|Jolly||||||',
                'Charizard||Charizardite Y|Blaze|Heat Wave,Solar Beam,Air Slash,Protect|Timid||||||',
                'Venusaur||Focus Sash|Chlorophyll|Sludge Bomb,Earth Power,Sleep Powder,Protect|Modest||||||',
                'Gholdengo||Choice Specs|Good as Gold|Make It Rain,Shadow Ball,Thunderbolt,Trick|Timid||||||',
            ]
            if label == 'incineroar_m_c':
                team_str = ']'.join(base5 + ['Whimsicott||Covert Cloak|Prankster|Tailwind,Moonblast,Encore,Protect|Timid||||||'])
            else:
                team_str = ']'.join([packed_mon] + base5)
            try:
                errs = pk.validate(team_str, preset)
                if isinstance(errs, dict):
                    errs = errs.get('errors', [])
                res_p[label] = {'valid': len(errs) == 0, 'errors': list(errs)}
            except Exception as e:
                res_p[label] = {'valid': False, 'errors': [str(e)]}
        val_results[preset] = res_p
    return {
        'version': getattr(pk, '__version__', 'unknown'),
        'wheel_sha256': WHEEL_SHA256,
        'all_formats': formats_list,
        'preset_validation_probe': val_results,
    }


def record_mc_reference_traces(engine_root: Path, pk, model, layout: SlotObservation, device: str, corpora, m6_plan) -> dict:
    """Record 2 deterministic M-C Showdown traces (1 CTS, 1 OTS) for frozen w256_10m_seed0."""
    from pikapro.rl import ChannelSession

    fmt = REGULATION.doubles_format
    corpus = corpora['train']
    t0 = corpus.runtime_team(corpus.team_ids[0])
    t1 = corpus.runtime_team(corpus.team_ids[1])
    traces = {}
    with SearchBridge(engine_root) as bridge:
        for mode_idx, mode in enumerate(('cts', 'ots')):
            gid = f'mc-freeze-{mode}'
            views = bridge.call({
                'op': 'reset', 'id': gid,
                'config': {'format_id': fmt, 'teams': [t0, t1], 'seed': [101 + mode_idx, 202, 303, 404], 'information_mode': mode},
            })['views']
            channels = [None, None]
            cursors = [0, 0]
            gens = [torch.Generator(device=device).manual_seed(9000 + mode_idx * 10 + s) for s in (0, 1)]
            decisions = []
            rewards = [0, 0]
            for _ in range(256):
                if all(v['request']['phase'] == 'terminal' for v in views):
                    break
                choices = [None, None]
                for s in (0, 1):
                    req = views[s]['request']
                    if not req['requires_action']:
                        continue
                    pkt = bridge.call({'op': 'player_channel', 'id': gid, 'side': s, 'cursor': cursors[s]})
                    if channels[s] is None:
                        channels[s] = ChannelSession(fmt, masks='joint', username=f'p{s + 1}', team=pkt['own_team'])
                    if pkt['lines']:
                        channels[s].feed_many(pkt['lines'])
                    cursors[s] = pkt['next_cursor']
                    channels[s].feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))
                    obs = layout.encode(channels[s].obs, channels[s].view)
                    mask = channels[s].mask
                    indexed = {_index(t, channels[s].view, pk): t for t in pkt['commands']}
                    common = np.zeros_like(mask)
                    common[list(indexed)] = mask[list(indexed)]
                    with torch.inference_mode():
                        logs, val = model(torch.as_tensor(obs[None, :], device=device),
                                          torch.as_tensor(common[None, :], device=device))
                        act = int(torch.multinomial(logs[0].exp(), 1, generator=gens[s]))
                    cmd = channels[s].choice(act)
                    k = pkt['commands'].index(cmd)
                    decisions.append({'side': s, 'phase': req['phase'], 'cmd': cmd, 'val': round(float(val[0]), 5)})
                    choices[s] = ({'decision_id': req['decision_id'], 'order': req['preview_orders'][k]}
                                  if req['phase'] == 'preview'
                                  else {'decision_id': req['decision_id'], 'codes': req['legal_pairs'][k]})
                step = bridge.call({'op': 'step', 'id': gid, 'choices': choices})
                if not step['accepted']:
                    views = step['views']
                    continue
                views = step['views']
                rewards = step['rewards']
            full = bridge.call({'op': 'full_log', 'id': gid})
            bridge.call({'op': 'close', 'id': gid})
            traces[mode] = {
                'rewards': rewards,
                'turns': full['turn'],
                'decisions_count': len(decisions),
                'decisions_sha256': digest(decisions),
                'public_log_sha256': digest(full['log']),
            }
    return traces


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze-out', type=Path, default=ROOT / 'tmp/mc-baseline-freeze-2026-12-01')
    p.add_argument('--md-out', type=Path, default=ROOT / 'tmp/md-release-gate-stage-2026-12-01')
    args = p.parse_args()

    freeze_out = fresh_output(args.freeze_out)
    md_out = fresh_output(args.md_out)
    freeze_out.mkdir(parents=True)
    md_out.mkdir(parents=True)

    mc_reg = REGULATION
    md_reg = Regulation(code='MD', year=REGULATION.year)

    parent, dex, corpora, work, _ = settings()
    build = archive.manifest(archive.checked(work['build']))
    engine_root = Path(build['engine_root'])
    m6_plan = archive.strict_json(ROOT / 'tmp/m6-goal-slot-v2-plan-01/plan.json')

    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    corpus_train = corpora['train']
    probe = VecEnv(FORMAT, n=1,
                   teams=((corpus_train.team(corpus_train.team_ids[0])['packed_team'],
                           corpus_train.team(corpus_train.team_ids[1])['packed_team']),),
                   threads=1, masks='joint', opponent='external')
    obs_columns = list(probe.observation['columns'])
    layout = SlotObservation.from_columns(obs_columns)
    slot_size = pk.ActionSpace(FORMAT).slot_size
    act_table = action_table(FORMAT)
    del probe

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    w256_ckpt = ROOT / 'cluster_artifacts/w256_10m_seed0/final.pt'
    w256_model, w256_cfg, w256_cursor = load_cluster_model(w256_ckpt, pk, layout, slot_size, device)
    w256_param_sha = parameter_hash(w256_model)

    showdown_probe = probe_showdown_formats(engine_root, [
        mc_reg.doubles_format, mc_reg.singles_format,
        md_reg.doubles_format, md_reg.singles_format,
    ])
    pikapro_probe = probe_pikapro_presets(pk)
    traces = record_mc_reference_traces(engine_root, pk, w256_model, layout, device, corpora, m6_plan)

    # Save observation columns and action table snapshots inside freeze dir.
    write_json(freeze_out / 'obs_columns.json', {'preset': FORMAT, 'count': len(obs_columns), 'columns': obs_columns})
    act_serial = {k: (v.tolist() if hasattr(v, 'tolist') else list(v)) for k, v in act_table.items()}
    write_json(freeze_out / 'action_table.json', {'preset': FORMAT, 'slot_size': slot_size, 'table': act_serial})

    mc_manifest = {
        'schema': 'mc-baseline-freeze-v1',
        'date': '2026-12-01',
        'regulation': {
            'code': mc_reg.code, 'display': mc_reg.display, 'slug': mc_reg.slug,
            'doubles_format': mc_reg.doubles_format, 'singles_format': mc_reg.singles_format,
        },
        'showdown_pin': binding(ROOT / 'config/simulator/pokemon_showdown.json'),
        'showdown_build_manifest': work['build'],
        'showdown_format_probe': showdown_probe,
        'pikapro_probe': pikapro_probe,
        'observation_schema': {
            'file': binding(freeze_out / 'obs_columns.json'),
            'columns_sha256': digest(obs_columns),
            'raw_width': layout.width,
            'encoded_size': layout.size,
        },
        'action_schema': {
            'file': binding(freeze_out / 'action_table.json'),
            'slot_size': slot_size,
            'joint_size': slot_size * slot_size,
            'table_sha256': digest(act_serial),
        },
        'dex': work['dex'],
        'rosters_and_panels': {
            'roster_921': binding(ROOT / 'tmp/m4-goal-slot-v2-engaging-bundle-04/stage/data/roster_921.json'),
            'panel_02': binding(ROOT / 'config/selfplay/m4_development_panel_02.json'),
            'panel_03': binding(ROOT / 'config/selfplay/m4_development_panel_03.json'),
            'm6_55_plan': binding(ROOT / 'tmp/m6-goal-slot-v2-plan-01/plan.json'),
            'm6_opening_ledger': binding(ROOT / 'tmp/selfplay-m6-final-opening.json'),
        },
        'frozen_models': {
            'w256_10m_seed0': {
                'checkpoint': binding(w256_ckpt),
                'summary': binding(ROOT / 'cluster_artifacts/w256_10m_seed0/summary.json'),
                'resume_manifest': binding(ROOT / 'cluster_artifacts/w256_10m_seed0/latest/resume.json'),
                'model_sha256': w256_param_sha,
                'parameters': sum(p.numel() for p in w256_model.parameters()),
                'cursor': w256_cursor,
            },
            'w128_393k_m6_confirmed': {
                'checkpoint': binding(ROOT / 'tmp/m4-goal-slot-v2-broad-01/final.pt'),
                'portable_bundle': binding(ROOT / 'tmp/m6-goal-slot-v2-portable-release-04/bundle-manifest.json'),
                'portable_replay': binding(ROOT / 'tmp/m6-goal-slot-v2-portable-release-04/portable-replay-report.json'),
            },
        },
        'reference_traces_w256': traces,
    }
    write_json(freeze_out / 'mc-freeze-manifest.json', mc_manifest)

    md_manifest = {
        'schema': 'md-release-gate-candidate-v1',
        'date_staged': '2026-12-01',
        'official_launch_utc': '2026-12-03T02:00:00Z',
        'official_launch_eastern': '2026-12-02 21:00 EST',
        'derived_regulation': {
            'code': md_reg.code,
            'display': md_reg.display,
            'slug': md_reg.slug,
            'doubles_format': md_reg.doubles_format,
            'singles_format': md_reg.singles_format,
            'team_filename': md_reg.team_filename,
            'pikalytics_filename': md_reg.pikalytics_filename,
            'dex_filename': md_reg.dex_filename,
            'opponent_csv_filename': md_reg.opponent_csv_filename,
        },
        'pre_launch_backend_readiness': {
            'showdown_has_md_doubles': showdown_probe['queried'][md_reg.doubles_format]['exists'],
            'showdown_has_md_singles': showdown_probe['queried'][md_reg.singles_format]['exists'],
            'pikapro_championsvgc_accepts_heatran': pikapro_probe['preset_validation_probe']['championsvgc']['heatran_m_d']['valid'],
            'pikapro_championsvgc_accepts_dondozo': pikapro_probe['preset_validation_probe']['championsvgc']['dondozo_m_d']['valid'],
            'pikapro_championsvgc_accepts_tatsugiri': pikapro_probe['preset_validation_probe']['championsvgc']['tatsugiri_m_d']['valid'],
            'pikapro_championsvgc_errors': {
                k: v['errors'] for k, v in pikapro_probe['preset_validation_probe']['championsvgc'].items()
            },
        },
        'transfer_baseline': {
            'mc_freeze_manifest': binding(freeze_out / 'mc-freeze-manifest.json'),
            'parent_checkpoint': binding(w256_ckpt),
            'parent_model_sha256': w256_param_sha,
            'inherited_games': w256_cursor.get('games', 10485760),
            'continuation_cli': (
                'python scripts/selfplay_slot_v2_train.py '
                '--config <md_config.json> '
                '--transfer-from cluster_artifacts/w256_10m_seed0/final.pt '
                '--out <md_run_dir>'
            ),
        },
        'post_launch_verification_checklist': [
            'Update Showdown pin once M-D format IDs and Dec 2026 balance patch land upstream',
            'Verify both derived M-D formats exist with correct gameType, preview/bring counts, clauses and team validation',
            'Add legal/illegal roster fixtures, Dondozo-Tatsugiri Commander doubles fixture, and Fire Boost persisting through Mega Evolution fixture',
            'Verify pikapro preset parity (or fall back to reference-only local eval/capture if pikapro lags)',
            'Revalidate 921 historical M-C teams under M-D and assemble fresh M-D team pool + alias-disjoint M-D final panel BEFORE fitting',
            'Measure unchanged w256 zero-shot M-D development score as the control before spending the 5.24M-game continuation tranche',
        ],
    }
    write_json(md_out / 'md-candidate-manifest.json', md_manifest)

    print('=== M-C BASELINE FROZEN & M-D CANDIDATE STAGED ===', flush=True)
    print(f'M-C freeze: {freeze_out / "mc-freeze-manifest.json"}', flush=True)
    print(f'M-D stage : {md_out / "md-candidate-manifest.json"}', flush=True)
    print('Showdown probe:', {k: v['exists'] for k, v in showdown_probe['queried'].items()}, flush=True)
    print('Pikapro championsvgc M-D newcomers:', md_manifest['pre_launch_backend_readiness']['pikapro_championsvgc_errors'], flush=True)
    print('M-C w256 reference traces:', traces, flush=True)


if __name__ == '__main__':
    main()
