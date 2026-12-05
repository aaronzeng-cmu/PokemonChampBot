"""Reproduce the November 25 simulator comparison. Run from the repository root."""
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "tmp/vgc-reset-research-20261125"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRATCH / "package"))
import pikapro
import pikapro.rl as rl
from config.regulation import REGULATION
from src.doubles.selfplay.corpus import verify_engine_manifest

FORMAT = "championsvgc"
EVENTS = ("|turn|", "|move|", "|switch|", "|faint|", "|win|", "|tie")
MANIFEST = ROOT / "tmp/selfplay-p0-verification-06/engine.json"


def replay(pair, case, reference):
    rng = random.Random(20261125 + case)
    seed = tuple(rng.randrange(65536) for _ in range(4))
    battle = pikapro.Battle(FORMAT, pair, seed, players=["p1", "p2"])
    lines = [">start " + json.dumps({"formatid": REGULATION.doubles_format, "seed": seed})]
    for side, team in enumerate(pair, 1):
        lines.append(f">player p{side} " + json.dumps({"name": f"p{side}", "team": team}))
    for _ in range(512):
        if battle.over:
            break
        choices = [(side, rng.choice(battle.legal_choices(side))) for side in range(2)
                   if battle.request_kind(side) != "wait"]
        assert choices
        for side, choice in choices:
            lines.append(f">p{side + 1} {choice}")
            battle.submit(side, choice)
    assert battle.over
    runner = """
const {BattleStream} = require('./dist/sim/battle-stream.js');
(async function () {
    const stream = new BattleStream({noCatch: true, replay: 'spectator'});
    await stream.write(require('node:fs').readFileSync(0, 'utf8').trimEnd());
    await stream.writeEnd();
    for await (const chunk of stream) console.log(chunk);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    ps = subprocess.run(["node", "-e", runner], input="\n".join(lines) + "\n",
                        text=True, encoding="utf-8", cwd=reference, capture_output=True, timeout=30, check=True)
    native_log, oracle_log = battle.log("spectator"), ps.stdout.splitlines()
    native = [line for line in native_log if line.startswith(EVENTS)]
    oracle = [line for line in oracle_log if line.startswith(EVENTS)]
    prefixes = EVENTS + ("|-",)
    observed = [line for line in native_log if line.startswith(prefixes)]
    expected = [line for line in oracle_log if line.startswith(prefixes)]
    diff = next(((i, a, b) for i, (a, b) in enumerate(zip_longest(observed, expected)) if a != b), None)
    return {"case": case, "seed": seed, "events": len(native), "first_difference": diff,
            "effect_lines": len(observed) - len(native),
            "native_result": native[-1], "oracle_result": oracle[-1] if oracle else None}


def vector(pairs, ots):
    env = rl.VecEnv(FORMAT, n=32, teams=pairs, threads=1, masks="joint", opponent="external",
                    reward="terminal", ots=ots, max_turns=200, hp="percent")
    out = env.reset(seed=20261125)
    rng = np.random.default_rng(19)
    h = hashlib.sha256()
    decisions = terminals = cutoffs = 0
    start = time.perf_counter()
    for _ in range(192):
        actions = env.sample_actions(rng)
        decisions += int(out.needs_action.sum())
        out = env.step(actions)
        for field in (actions, out.obs, out.masks, out.reward, out.terminated, out.truncated):
            h.update(field.tobytes())
        terminals += int(out.terminated.sum())
        cutoffs += int(out.truncated.sum())
        assert np.all(out.reward.sum(axis=1) == 0) and np.all(out.reward[~out.terminated] == 0)
    return {"actor_decisions": decisions, "terminals": terminals, "cutoffs": cutoffs,
            "obs_shape": list(out.obs.shape), "mask_shape": list(out.masks.shape),
            "trace_sha256": h.hexdigest(), "seconds_including_hashing": time.perf_counter() - start}


if __name__ == "__main__":
    assert pikapro.__version__ == "0.2.0" and pikapro.ACTION_SPACE_VERSION == 1
    reference = Path(json.loads(MANIFEST.read_text(encoding="utf-8"))["runtime_tree"]["root"])
    engine = verify_engine_manifest(MANIFEST, reference)
    corpus_bytes = (ROOT / "tmp/selfplay-p1b-build-05/corpus-train.json").read_bytes()
    corpus_hash = hashlib.sha256(corpus_bytes).hexdigest()
    assert corpus_hash == "cd138dbbe33aa82ef126ee980040a38cb587cd40b84a09007f0d354957676dc8"
    corpus = json.loads(corpus_bytes)
    assert corpus["split"] == "train" and not corpus["sealed"] and corpus["format_id"] == REGULATION.doubles_format
    teams = sorted(corpus["teams"], key=lambda t: t["semantic_team_id"])
    errors = Counter()
    accepted = []
    for i, team in enumerate(teams):
        problems = pikapro.validate(team["packed_team"], FORMAT)
        if problems:
            errors.update(problems)
        else:
            accepted.append(i)
    rng = random.Random(20261125)
    chosen = rng.sample(accepted, 32)
    pairs = [(teams[a]["packed_team"], teams[b]["packed_team"]) for a, b in zip(chosen[::2], chosen[1::2])]
    out = {"package": pikapro.__version__, "action_version": pikapro.ACTION_SPACE_VERSION,
           "train_teams": len(teams), "accepted": len(accepted), "training_corpus_sha256": corpus_hash,
           "reference_commit": engine["actual"]["commit"], "reference_tree_sha256": engine["tree_sha256"],
           "validation_errors": dict(errors), "team_indices": chosen,
           "vector": {}, "replays": []}
    for ots in (False, True):
        first = vector(pairs, ots)
        again = vector(pairs, ots)
        assert first["trace_sha256"] == again["trace_sha256"]
        out["vector"][str(ots)] = first
    for i, pair in enumerate(pairs):
        out["replays"].append(replay(pair, i, reference))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    (SCRATCH / "result.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"validator {len(accepted)}/{len(teams)}, matching event streams "
          f"{sum(r['first_difference'] is None for r in out['replays'])}/{len(pairs)}")
