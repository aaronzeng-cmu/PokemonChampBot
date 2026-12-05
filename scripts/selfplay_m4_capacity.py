"""Milestone 4 diagnostic: is imitation of the heuristic limited by model capacity? (offline, plays nothing)

The typed policy has width 64, one transformer block, 4 heads and a 128-wide feed-forward layer: 517k parameters,
against 8.7M in Shao's reported network. Warm-started from P3BS, 2,048 imitation steps on 16,384 heuristic-labelled
states reach 78.9% agreement on the training states and 72.5% on validation (ancestry 2026103001, stronger-teacher
study). That underfits its own training data.

Two models train from scratch under the same imitation stage: the same 16,384 states, labels, episode split, batch
64, microbatch 8, 2,048 steps, AdamW at the learner's settings and the same seed. The arms differ only in size:
``scratch-64`` (the current width 64, 1 block, ffn 128) and ``scratch-128`` (width 128, 2 blocks, ffn 256).
Encodings do not depend on width, so both see identical inputs.

Frozen reading: if ``scratch-128`` beats ``scratch-64`` on training agreement by at least 5 points and on validation
agreement by at least 3, capacity limits imitation, and a larger policy is the next candidate change. Otherwise the
limit is elsewhere (features, labels or steps). Spent training states only. Diagnostic only.
"""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.batched_pilot import optimizer_for  # noqa: E402
from src.doubles.selfplay.campaign_preparation import fresh_output, seal  # noqa: E402
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.tactical_model import TypedDexModel  # noqa: E402
from src.doubles.selfplay.tactical_supervision import warm_start  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_teacher as T  # noqa: E402
import scripts.selfplay_m4_teacher_strength as S  # noqa: E402

SIZES = {'scratch-64':{'width':64, 'blocks':1, 'heads':4, 'ffn':128}, 'scratch-128':{'width':128, 'blocks':2, 'heads':4, 'ffn':256}}
SEED = 2026112675


def run(arm, seed, out):
    import torch
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, _, _ = stage_models(parent, accepted, seed, 'final'); M3.typeless(models); ref = models['learner']
    saved = T.DESIGN['teacher']; T.DESIGN['teacher'] = S.DESIGN['strong']
    try:
        samples = T.teacher_samples(seed, ref, dex)
    finally:
        T.DESIGN['teacher'] = saved
    config = {k:v for k, v in ref.config.items() if k != 'public_dex_codec'} | SIZES[arm]
    torch.manual_seed(SEED); model = TypedDexModel(config, ref.vocabulary, dex).to(next(ref.parameters()).device).eval()
    del models
    t = S.DESIGN['strong']; opt = optimizer_for(model, parent['learner'])
    metrics = warm_start(model, opt, samples, {'teacher_steps':t['steps'], 'teacher_batch':t['batch'], 'teacher_microbatch':t['microbatch'],
                                               'teacher_seed':t['seed']})
    write_json(out/'metrics.json', {k:v for k, v in metrics.items() if k != 'steps'} | {'samples':len(samples), 'arm':arm, 'config':config,
               'parameters':sum(p.numel() for p in model.parameters()), 'validation_samples':sum(s.partition == 'validation' for s in samples)})
    print(arm, {p:{k:round(v, 4) for k, v in d.items() if isinstance(v, float)} for p, d in metrics['post'].items()}, round(time.perf_counter()-started), flush=True)
    return seal(out, {'schema':'m4-capacity-imitation-v1', 'arm':arm, 'ancestry':seed, 'seconds':time.perf_counter()-started, 'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--arm', choices=tuple(SIZES)); p.add_argument('--scaled', type=int, default=0)
    p.add_argument('--ancestry', type=int, default=2026103001); p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.scaled:
        print(run_scaled(a.ancestry, a.scaled, a.out))
    else:
        print(run(a.arm, a.ancestry, a.out))


# --- Data-scaling follow-up: the same two sizes on 3x the states, from the archived large-batch games ---------------
#
# Frozen reading for the follow-up: if scratch-128's validation agreement on the larger set beats scratch-64's by at
# least 3 points, imitation is data-and-capacity limited (a larger policy needs more teacher states). If both stay
# near 72-73%, the limit is in what the policy sees (features or labels), not size or data.

def bigbatch_samples(seed, model, dex, n):
    """Stream whole games in a fixed digest order, encoding each state as it is read (memory bounded by the samples).

    Every state of a game shares its episode partition, so validation games never contribute training states.
    """
    from src.doubles.selfplay.diverse_coordinates import canonical
    from src.doubles.selfplay.diverse_opponents import JointHeuristic
    from src.doubles.selfplay.experiment_storage import read_batch
    from src.doubles.selfplay.provenance import digest
    from src.doubles.selfplay.smoke_model import from_json
    from src.doubles.selfplay.tactical_features import encode
    from src.doubles.selfplay.tactical_supervision import TeacherSample, episode_partition
    import scripts.selfplay_m4_baseline_variance as BV
    rows = BV.learner_rows(seed); games = []
    for k in range(BV.ROUNDS):
        folder = BV.RUN/'runs'/f'ancestry-{seed}'/f'big-{k:03}'/'games'; records = archive.strict_json(folder/'games.json')
        games += [(k, folder, r, rec) for r, rec in zip(rows[BV.GAMES*k:BV.GAMES*(k+1)], records, strict=True)]
    games.sort(key=lambda x: digest(['m4-capacity-game', seed, x[0], x[2]['context_id']]))
    t = S.DESIGN['strong']; heuristic = JointHeuristic(dex); out, seen, used = [], {}, 0
    for k, folder, r, rec in games:
        g = read_batch(folder, [r], [rec])[0]; used += 1; context = f'{k}-{r["context_id"]}'
        part = episode_partition(context, t['seed'], t['validation_modulus'])
        for side in [r['learner_side']] + ([1-r['learner_side']] if r['opponent'] == 'current' else []):
            for step in g['trajectories'][side]:
                actor = from_json(step['actor']); chart = canonical(actor); h = heuristic.decision(actor).candidate
                m = len(chart.actor.preview_orders if chart.actor.phase == 'preview' else chart.actor.pairs)
                q = [0.]*m; q[chart.to_canonical[h]] = 1.; key = digest(chart.actor.as_json())
                if seen.setdefault(key, part) != part:
                    continue
                out.append(TeacherSample(encode(chart.actor, model.config), tuple(q), context, part, key))
        if len(out) >= n:
            break
    return out[:n], used


def run_scaled(seed, n, out):
    import torch
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    from src.doubles.selfplay import fast_path
    fast_path.enable()
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, _, _ = stage_models(parent, accepted, seed, 'final'); M3.typeless(models); ref = models['learner']
    samples, pool = bigbatch_samples(seed, ref, dex, n); print('samples', len(samples), 'from games', pool, round(time.perf_counter()-started), flush=True)
    t = S.DESIGN['strong']; results = {}
    for arm, size in SIZES.items():
        config = {k:v for k, v in ref.config.items() if k != 'public_dex_codec'} | size
        torch.manual_seed(SEED); model = TypedDexModel(config, ref.vocabulary, dex).to(next(ref.parameters()).device).eval()
        opt = optimizer_for(model, parent['learner'])
        metrics = warm_start(model, opt, samples, {'teacher_steps':t['steps'], 'teacher_batch':t['batch'], 'teacher_microbatch':t['microbatch'],
                                                   'teacher_seed':t['seed']})
        results[arm] = {k:v for k, v in metrics.items() if k != 'steps'} | {'config':config, 'parameters':sum(p.numel() for p in model.parameters())}
        print(arm, {p:{k:round(v, 4) for k, v in d.items() if isinstance(v, float)} for p, d in metrics['post'].items()}, round(time.perf_counter()-started), flush=True)
        del model, opt; torch.cuda.empty_cache()
    write_json(out/'metrics.json', {'samples':len(samples), 'validation_samples':sum(s.partition == 'validation' for s in samples),
                                    'games_read':pool, 'source':'tmp/selfplay-m4-bigbatch-02', 'arms':results})
    return seal(out, {'schema':'m4-capacity-scaled-v1', 'ancestry':seed, 'seconds':time.perf_counter()-started, 'final_family_games':0})


if __name__ == '__main__':
    main()
