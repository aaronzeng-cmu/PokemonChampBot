"""Generate standalone Pokémon Showdown HTML replays + index.html for human assessment of NativeSlotPolicyV2."""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.selfplay_native_evaluate import _opponent  # noqa: E402
from scripts.selfplay_native_teacher import _index, settings  # noqa: E402
from scripts.selfplay_slot_v2_reference_bench import load_frozen_slot_v2  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_projector import Projector  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


SHOWDOWN_REPLAY_HTML = """<!DOCTYPE html>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #14171f; color: #e8ecf3; }}
  .banner {{ padding: 12px 20px; background: #1e2330; border-bottom: 1px solid #2d3548; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
  .banner a {{ color: #7cc4ff; text-decoration: none; }}
  .meta {{ font-size: 13px; color: #a7b3c9; }}
  .wrapper {{ max-width: 1100px; margin: 16px auto; padding: 0 12px; }}
</style>
<div class="banner">
  <div>
    <strong>{title}</strong>
    <div class="meta">{subtitle}</div>
  </div>
  <div><a href="index.html">&larr; Back to Replay Gallery</a></div>
</div>
<div class="wrapper">
  <div class="battle"></div>
  <div class="battle-log"></div>
  <div class="replay-controls"></div>
  <div class="replay-controls-2"></div>
</div>
<script type="text/plain" class="battle-log-data">
{log}
</script>
<script src="https://play.pokemonshowdown.com/js/replay-embed.js"></script>
"""

LOG_BRIDGE_JS = """#!/usr/bin/env node
"use strict";
const path = require("path");
const readline = require("readline");
const {ReferenceBattle, loadEngine} = require("./selfplay_reference_env");
const {command} = require("./selfplay_actions");
const root = path.resolve(process.argv[2]);
const Sim = loadEngine(root);
const {extractChannelMessages} = require(path.join(root, "dist/sim/battle"));
const envs = new Map();
function run(op) {
  if (op.op === "reset") {
    const env = new ReferenceBattle(Sim, op.config);
    envs.set(op.id, env);
    return {views: env.views()};
  }
  const env = envs.get(op.id);
  if (op.op === "player_channel") {
    const visible = extractChannelMessages(env.battle.log.slice(op.cursor).join("\\n"), [op.side + 1]);
    const view = env.view(op.side);
    const req = view.request;
    let commands = [];
    if (req.requires_action) {
      const choices = req.phase === "preview"
        ? req.preview_orders.map(order => ({decision_id: req.decision_id, order}))
        : req.legal_pairs.map(codes => ({decision_id: req.decision_id, codes}));
      commands = choices.map(choice => command(env, op.side, req, choice));
    }
    return {
      lines: visible[op.side + 1] || [],
      next_cursor: env.battle.log.length,
      request: env.battle.sides[op.side].activeRequest,
      commands,
      own_team: op.cursor === 0 ? Sim.Teams.pack(env.rosters[op.side].map(m => m.set)) : null,
    };
  }
  if (op.op === "step") return env.step(op.choices);
  if (op.op === "full_log") {
    // Public spectator log (channel 0) suitable for Showdown HTML replay viewer.
    const pub = extractChannelMessages(env.battle.log.join("\\n"), [0])[0] || [];
    return {log: pub.join("\\n"), winner: env.battle.winner, turn: env.battle.turn};
  }
  if (op.op === "close") { envs.delete(op.id); return {closed: true}; }
  throw Error("Unsupported op: " + op.op);
}
const rl = readline.createInterface({input: process.stdin});
rl.on("line", line => {
  const msg = JSON.parse(line);
  const results = msg.operations.map(op => {
    try { return {ok: true, result: run(op)}; }
    catch (e) { return {ok: false, error: String(e.message)}; }
  });
  process.stdout.write(JSON.stringify({results}) + "\\n");
});
"""


class LogBridge:
    def __init__(self, script_path: Path, engine_root: Path):
        self.proc = subprocess.Popen(
            [shutil.which('node'), str(script_path), str(engine_root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', bufsize=1,
        )
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=lambda: [self._q.put(l) for l in self.proc.stdout] or self._q.put(None), daemon=True).start()

    def call(self, op: dict):
        self.proc.stdin.write(json.dumps({'operations': [op]}, separators=(',', ':')) + '\n')
        self.proc.stdin.flush()
        line = self._q.get(timeout=60)
        res = json.loads(line)['results'][0]
        require(res['ok'], str(res.get('error')))
        return res['result']

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def _play_one(bridge, pk, model, layout, device, projector, opp_name, opponent, row, teams_runtime, gid):
    from pikapro.rl import ChannelSession

    fmt = REGULATION.doubles_format
    views = bridge.call({
        'op': 'reset', 'id': gid,
        'config': {'format_id': fmt, 'teams': teams_runtime, 'seed': row['seed'], 'information_mode': row['mode']},
    })['views']
    channels = [None, None]
    cursors = [0, 0]
    rngs = [torch.Generator(device=device).manual_seed(row['policy_seeds'][s]) for s in (0, 1)]
    side = row['learner_side']
    rewards = None

    for _ in range(256):
        if all(v['request']['phase'] == 'terminal' for v in views):
            break
        choices = [None, None]
        for s in (0, 1):
            req = views[s]['request']
            if not req['requires_action']:
                continue
            use_model = (s == side) or (opp_name == 'mirror')
            if not use_model:
                actor = projector(views[s])
                k = int(opponent.decision(actor).candidate)
            else:
                pkt = bridge.call({'op': 'player_channel', 'id': gid, 'side': s, 'cursor': cursors[s]})
                if channels[s] is None:
                    channels[s] = ChannelSession(fmt, masks='joint', username=f'p{s + 1}', team=pkt['own_team'])
                channels[s].feed_many(pkt['lines'])
                cursors[s] = pkt['next_cursor']
                channels[s].feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))
                obs = layout.encode(channels[s].obs, channels[s].view)
                mask = channels[s].mask
                indexed = {_index(t, channels[s].view, pk): t for t in pkt['commands']}
                common = np.zeros_like(mask)
                common[list(indexed)] = mask[list(indexed)]
                with torch.no_grad():
                    logs, _ = model(torch.as_tensor(obs[None, :], device=device),
                                    torch.as_tensor(common[None, :], device=device))
                    action = int(torch.multinomial(logs[0].exp(), 1, generator=rngs[s]))
                cmd = channels[s].choice(action)
                k = pkt['commands'].index(cmd)
            choices[s] = ({'decision_id': req['decision_id'], 'order': req['preview_orders'][k]}
                          if req['phase'] == 'preview'
                          else {'decision_id': req['decision_id'], 'codes': req['legal_pairs'][k]})
        step = bridge.call({'op': 'step', 'id': gid, 'choices': choices})
        require(step['accepted'], 'Step rejected')
        views = step['views']
        rewards = step['rewards']

    full = bridge.call({'op': 'full_log', 'id': gid})
    bridge.call({'op': 'close', 'id': gid})
    return rewards, full['log'], full['turn']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'tmp/m6-goal-slot-v2-human-replays')
    args = p.parse_args()

    out = fresh_output(args.out)
    out.mkdir(parents=True)
    bridge_js = ROOT / 'scripts/selfplay_m6_log_bridge.js'
    bridge_js.write_text(LOG_BRIDGE_JS, encoding='utf-8')

    parent, dex, corpora, work, _ = settings()
    build_manifest = archive.manifest(archive.checked(work['build']))
    device = parent['design']['device']
    pk, model, layout, _, _ = load_frozen_slot_v2(ROOT / 'tmp/m4-goal-slot-v2-broad-01/report.json', device)
    projector = Projector(dex)

    spent_plan = archive.strict_json(ROOT / 'tmp/m4-goal-occupied-mirrored-screen-02/plan.json')
    tids = spent_plan['teams']['ids']
    rows = spent_plan['rows']['2026103001']
    corpus = corpora['train']

    bridge = LogBridge(bridge_js, Path(build_manifest['engine_root']))
    gallery = []
    try:
        # Collect 1 Win + 1 Loss per opponent (heuristic, variant, helper) + 2 Mirror battles (CTS & OTS).
        targets = [
            ('heuristic', 'cts', 1),
            ('heuristic', 'ots', -1),
            ('variant', 'ots', 1),
            ('variant', 'cts', -1),
            ('helper', 'cts', 1),
            ('helper', 'ots', -1),
            ('mirror', 'cts', None),
            ('mirror', 'ots', None),
        ]
        used_ids = set()
        for idx, (opp_name, mode, wanted_reward) in enumerate(targets, start=1):
            opp = (HelperMaxDamage(dex, visible_gender=True) if opp_name == 'helper'
                   else None if opp_name == 'mirror'
                   else _opponent(opp_name, dex))
            try:
                chosen = None
                for row in rows:
                    if row['mode'] != mode or row['id'] in used_ids:
                        continue
                    teams_rt = [[corpus.runtime_team(tids[ti])[p] for p in perm]
                                for ti, perm in zip(row['teams'], row['permutations'], strict=True)]
                    rewards, raw_log, turns = _play_one(
                        bridge, pk, model, layout, device, projector, opp_name, opp, row, teams_rt, f'g-{idx}-{row["id"]}'
                    )
                    lr = rewards[row['learner_side']]
                    if wanted_reward is None or lr == wanted_reward:
                        chosen = (row, teams_rt, rewards, raw_log, turns)
                        used_ids.add(row['id'])
                        break
                require(chosen is not None, f'Could not find {opp_name}/{mode}/{wanted_reward}')
                row, teams_rt, rewards, raw_log, turns = chosen
                ls = row['learner_side']
                p1_name = 'NativeSlotPolicyV2' if (ls == 0 or opp_name == 'mirror') else f'Opponent ({opp_name})'
                p2_name = 'NativeSlotPolicyV2' if (ls == 1 or opp_name == 'mirror') else f'Opponent ({opp_name})'
                if opp_name == 'mirror':
                    p1_name, p2_name = 'NativeSlotPolicyV2 (P1)', 'NativeSlotPolicyV2 (P2)'
                # Replace generic player names in log so the Showdown viewer displays clear labels.
                log = raw_log.replace('|player|p1|Player 1|', f'|player|p1|{p1_name}|').replace(
                    '|player|p2|Player 2|', f'|player|p2|{p2_name}|'
                ).replace('|win|Player 1', f'|win|{p1_name}').replace('|win|Player 2', f'|win|{p2_name}')
                outcome_label = 'Mirror' if opp_name == 'mirror' else ('WIN' if rewards[ls] == 1 else 'LOSS')
                fname = f'{idx:02d}_slotv2_vs_{opp_name}_{mode}_{outcome_label.lower()}.html'
                t0_sp = ', '.join(m['species'] for m in teams_rt[0])
                t1_sp = ', '.join(m['species'] for m in teams_rt[1])
                title = f'Replay {idx:02d}: NativeSlotPolicyV2 vs {opp_name} ({mode.upper()}, {outcome_label})'
                subtitle = f'Format: {REGULATION.doubles_format} · Turns: {turns} · P1 ({p1_name}): {t0_sp} | P2 ({p2_name}): {t1_sp}'
                (out / fname).write_text(
                    SHOWDOWN_REPLAY_HTML.format(
                        title=html.escape(title),
                        subtitle=html.escape(subtitle),
                        log=log.replace('</script>', '<\\/script>'),
                    ),
                    encoding='utf-8',
                )
                gallery.append({
                    'file': fname, 'opponent': opp_name, 'mode': mode.upper(), 'outcome': outcome_label,
                    'turns': turns, 'learner_side': f'P{ls + 1}', 'p1_team': t0_sp, 'p2_team': t1_sp,
                })
                print(f'Wrote {fname} ({turns} turns)', flush=True)
            finally:
                if isinstance(opp, HelperMaxDamage):
                    opp.close()
    finally:
        bridge.close()
        if bridge_js.exists():
            bridge_js.unlink()

    # Build clean index.html landing page.
    rows_html = '\n'.join(
        f'<tr><td><a href="{g["file"]}">{g["file"]}</a></td><td>{g["opponent"]}</td>'
        f'<td>{g["mode"]}</td><td><strong>{g["outcome"]}</strong> ({g["learner_side"]})</td>'
        f'<td>{g["turns"]}</td><td>{html.escape(g["p1_team"])}</td><td>{html.escape(g["p2_team"])}</td></tr>'
        for g in gallery
    )
    index_html = f"""<!DOCTYPE html>
<meta charset="utf-8" />
<title>NativeSlotPolicyV2 (Milestone 6 Confirmed) — Human Replay Gallery</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 28px auto; max-width: 1180px; background: #14171f; color: #e8ecf3; padding: 0 16px; }}
  h1 {{ margin-bottom: 6px; }}
  p {{ color: #a7b3c9; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 18px; font-size: 14px; }}
  th, td {{ border: 1px solid #2d3548; padding: 10px 12px; text-align: left; vertical-align: top; }}
  th {{ background: #1e2330; }}
  tr:nth-child(even) {{ background: #181c26; }}
  a {{ color: #7cc4ff; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
<h1>NativeSlotPolicyV2 — Showdown HTML Replay Gallery</h1>
<p>Milestone 6 confirmed checkpoint (<code>final.pt</code>, 67.07% vs heuristic / 63.64% vs variant / 68.94% vs helper on 55 final families). Click any replay below to open the interactive Pokémon Showdown viewer in your browser (includes wins, losses, CTS/OTS, and self-play mirrors).</p>
<table>
  <thead><tr><th>Replay File</th><th>Opponent</th><th>Sheet</th><th>Result</th><th>Turns</th><th>P1 Roster</th><th>P2 Roster</th></tr></thead>
  <tbody>{rows_html}</tbody>
</table>
"""
    (out / 'index.html').write_text(index_html, encoding='utf-8')
    write_json(out / 'gallery.json', {'replays': gallery})
    print(f'Wrote gallery index: {out / "index.html"} ({len(gallery)} replays)', flush=True)


if __name__ == '__main__':
    main()
