"""Build an Engaging bundle that continues a finished Doubles tranche (default: v3 -> "v4").

Reuses ``selfplay_md_engaging_package_v3.py`` (same trainer closure, spread-prioritized configs,
verification gate, Slurm script) and retargets it: the parent becomes ``--parent`` (default the finished
v3 tranche, 26.21M cumulative games), the previous parent joins the pinned league anchors, the roster is
``--roster`` and the run gets its own folder name so extraction never overwrites a finished run.

    python scripts/selfplay_md_engaging_package_continue.py --out tmp/md-engaging-bundle-05
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import selfplay_md_engaging_package_v3 as base  # noqa: E402
from src.doubles.selfplay.common import require  # noqa: E402

OLD_PARENT = 'data/parent_md_tranche_v2_5m_seed0.pt'
NEW_PARENT = 'data/parent_md.pt'
OLD_RUN = 'md_tranche_v3_5m_spread_prio_seed0'


def parent_games(path: Path) -> int:
    cursor = torch.load(path, weights_only=False, map_location='cpu')['cursor']
    return int(cursor['games']) + int(cursor.get('inherited_games', 0))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, required=True, help='new output directory (must not exist)')
    ap.add_argument('--parent', type=Path,
                    default=ROOT / 'cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt')
    ap.add_argument('--extra-anchor', type=Path, default=base.PARENT_CKPT,
                    help='added to the pinned anchors (default: v2, the previous parent)')
    ap.add_argument('--roster', type=Path, default=base.DATA_DIR / 'md_train_roster_v4.json')
    ap.add_argument('--name', default='slot_v2_md_engaging_v4')
    ap.add_argument('--run-name', default='md_tranche_v4_5m_r4_seed0')
    ap.add_argument('--seed', type=int, default=2026120830)
    args = ap.parse_args()
    for p in (args.parent, args.extra_anchor, args.roster):
        require(p.is_file(), f'missing input: {p}')
    inherited = parent_games(args.parent)
    target = inherited + 20480 * 256
    old_parent_label = base.PARENT_CKPT.parent.name

    def retarget(stage: Path) -> None:
        (stage / OLD_PARENT).unlink()
        shutil.copy2(args.parent, stage / NEW_PARENT)
        shutil.copy2(args.extra_anchor, stage / 'data/anchor_md_v2.pt')
        for cfg_path in (stage / 'configs').glob('*.json'):
            cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
            cfg['pinned_anchor_checkpoints'] = list(cfg['pinned_anchor_checkpoints']) + ['data/anchor_md_v2.pt']
            if cfg_path.name == 'md_tranche_v3_5m_spread_prio.json':
                cfg['seed'] = args.seed
            cfg_path.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8', newline='\n')
        edits = {
            'scripts/verify_md_cluster_env.py': [
                (OLD_PARENT, NEW_PARENT),
                ('20971520', str(inherited)),
                ("int(saved_state.get('pinned_count', 0)) == 3", "int(saved_state.get('pinned_count', 0)) == 4"),
                ('Expected 3 pinned anchors (v2 + w256 + v1)', 'Expected 4 pinned anchors (parent + w256 + v1 + v2)'),
            ],
            'slurm/train_slot_v2_md_v3.sbatch': [
                (OLD_PARENT, NEW_PARENT),
                (OLD_RUN, args.run_name),
                ('--job-name=pkmn-md-v3', '--job-name=pkmn-md-v4'),
                ('Starting Regulation M-D v3 tranche', 'Starting Regulation M-D continuation tranche'),
            ],
            'CLUSTER_AGENT_README.md': [
                (OLD_PARENT, NEW_PARENT),
                (OLD_RUN, args.run_name),
                ('`20.97M -> 26.21M`', f'`{inherited / 1e6:.2f}M -> {target / 1e6:.2f}M`'),
                ('20.97M -> 26.21M', f'{inherited / 1e6:.2f}M -> {target / 1e6:.2f}M'),
                ('`inherited_games: 20971520`', f'`inherited_games: {inherited}`'),
                ('`pinned_anchor_count: 3`', '`pinned_anchor_count: 4`'),
            ],
        }
        for rel, pairs in edits.items():
            path = stage / rel
            text = path.read_text(encoding='utf-8')
            for old, new in pairs:
                if old in text:
                    text = text.replace(old, new)
            path.write_text(text, encoding='utf-8', newline='\n')
        note = (f'\n## Continuation\n\nParent: `{NEW_PARENT}` = `{args.parent.parent.name}/final.pt` '
                f'({inherited:,} cumulative games). Pinned anchors: parent + w256 + v1 + `{old_parent_label}` '
                f'(`data/anchor_md_v2.pt`). Roster: `{args.roster.name}`. Run name `{args.run_name}`, seed {args.seed}. '
                f'Target {target:,} cumulative games.\n')
        readme = stage / 'CLUSTER_AGENT_README.md'
        readme.write_text(readme.read_text(encoding='utf-8') + note, encoding='utf-8', newline='\n')

    base.PARENT_CKPT = args.parent
    base.run(args.out.resolve(), args.roster.resolve(), args.name, post_stage=retarget)
    print(f'parent={args.parent} inherited_games={inherited:,} target={target:,} run={args.run_name}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
