"""Build an Engaging bundle for a wider M-D doubles policy initialised from a distilled student.

Reuses ``selfplay_md_engaging_package_v3.py`` (trainer closure, verification gate, Slurm script) and
retargets it: no transfer parent; the run starts from ``--init`` (``distill_wide_student.py`` output,
width 512) through the config's ``imitation_checkpoint``; v2 and v3 join w256 and v1 as pinned league
anchors (the trainer sizes each anchor from its own weights). Fresh PPO counts games from 0.

    python scripts/selfplay_md_engaging_package_wide.py --init build/students/w512_distill/final.pt --out tmp/md-engaging-bundle-06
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
INIT = 'data/init_md_wide.pt'
OLD_RUN = 'md_tranche_v3_5m_spread_prio_seed0'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, required=True, help='new output directory (must not exist)')
    ap.add_argument('--init', type=Path, required=True, help='distilled wide student final.pt')
    ap.add_argument('--anchor-v2', type=Path, default=ROOT / 'cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt')
    ap.add_argument('--anchor-v3', type=Path, default=ROOT / 'cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt')
    ap.add_argument('--roster', type=Path, default=base.DATA_DIR / 'md_train_roster_v4.json')
    ap.add_argument('--name', default='slot_v2_md_engaging_w512')
    ap.add_argument('--run-name', default='md_wide_w512_5m_seed0')
    ap.add_argument('--seed', type=int, default=2026120950)
    ap.add_argument('--lr', type=float, default=1.0e-4)
    ap.add_argument('--lr-min', type=float, default=1.0e-5)
    args = ap.parse_args()
    for p in (args.init, args.anchor_v2, args.anchor_v3, args.roster):
        require(p.is_file(), f'missing input: {p}')
    init_cfg = torch.load(args.init, weights_only=True, map_location='cpu')['config']
    width, cond = int(init_cfg['width']), int(init_cfg['cond_dim'])

    def retarget(stage: Path) -> None:
        (stage / OLD_PARENT).unlink()
        shutil.copy2(args.init, stage / INIT)
        shutil.copy2(args.anchor_v2, stage / 'data/anchor_md_v2.pt')
        shutil.copy2(args.anchor_v3, stage / 'data/anchor_md_v3.pt')
        for cfg_path in (stage / 'configs').glob('*.json'):
            cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
            cfg.update(schema='slot-v2-md-wide-v1', width=width, cond_dim=cond, imitation_checkpoint=INIT,
                       ppo_lr=args.lr, ppo_lr_min=args.lr_min)
            cfg['pinned_anchor_checkpoints'] = list(cfg['pinned_anchor_checkpoints']) + [
                'data/anchor_md_v2.pt', 'data/anchor_md_v3.pt']
            if cfg_path.name == 'md_tranche_v3_5m_spread_prio.json':
                cfg['seed'] = args.seed
            cfg_path.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8', newline='\n')
        edits = {
            'scripts/verify_md_cluster_env.py': [
                ("'--transfer-from', str(parent), ", ''),
                ("require(s_ctrl['cursor']['inherited_games'] == 20971520,", "require(s_ctrl['cursor']['inherited_games'] == 0,"),
                ("f'Expected inherited_games=20971520, got", "f'Expected inherited_games=0 (fresh wide run), got"),
                ("int(saved_state.get('pinned_count', 0)) == 3", "int(saved_state.get('pinned_count', 0)) == 5"),
                ('Expected 3 pinned anchors (v2 + w256 + v1)', 'Expected 5 pinned anchors (init + w256 + v1 + v2 + v3)'),
                (OLD_PARENT, 'data/anchor_md_v3.pt'),
            ],
            'slurm/train_slot_v2_md_v3.sbatch': [
                ('--transfer-from "$PARENT_CKPT" ', ''),
                (OLD_PARENT, INIT),
                (OLD_RUN, args.run_name),
                ('--job-name=pkmn-md-v3', '--job-name=pkmn-md-w512'),
                ('Starting Regulation M-D v3 tranche from: $PARENT_CKPT',
                 'Starting Regulation M-D wide tranche (imitation init in the config)'),
            ],
            'CLUSTER_AGENT_README.md': [(OLD_PARENT, INIT), (OLD_RUN, args.run_name)],
        }
        for rel, pairs in edits.items():
            path = stage / rel
            text = path.read_text(encoding='utf-8')
            for old, new in pairs:
                require(old in text or rel == 'CLUSTER_AGENT_README.md', f'{rel}: expected text not found: {old!r}')
                text = text.replace(old, new)
            path.write_text(text, encoding='utf-8', newline='\n')
        note = (f'\n## Wide model\n\nFresh PPO from `{INIT}` (width {width}, cond_dim {cond}, distilled from '
                f'`{init_cfg.get("distilled_from")}`, {init_cfg.get("distill_decisions")} decisions). Pinned anchors: '
                f'init + w256 + v1 + v2 + v3. Roster `{args.roster.name}`, run `{args.run_name}`, seed {args.seed}, '
                f'lr {args.lr} -> {args.lr_min}. The trainer ignores --transfer-from here; games count from 0.\n')
        readme = stage / 'CLUSTER_AGENT_README.md'
        readme.write_text(readme.read_text(encoding='utf-8') + note, encoding='utf-8', newline='\n')

    base.PARENT_CKPT = args.anchor_v3  # base.run requires a parent file; retarget() removes it
    base.run(args.out.resolve(), args.roster.resolve(), args.name, post_stage=retarget)
    print(f'init={args.init} width={width} run={args.run_name}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
