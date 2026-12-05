"""Lockstep protocol parity between Pikapro and the pinned reference engine (milestone 1 groundwork).

Plays training-team games with random legal joint commands chosen from the reference's
own decision requests. The same Showdown choice strings go to Pikapro. At every decision
boundary it compares each player's Showdown request JSON and the player's
privacy-resolved protocol stream (reference ``|split|`` resolution vs Pikapro
``log(player)``), ignoring only wall-clock and header lines.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'tmp/vgc-reset-research-20261125/package'))
import pikapro  # noqa: E402

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.reference_env import ReferencePool  # noqa: E402

FORMAT = 'championsvgc'
SKIP = ('|t:|', '|gametype|', '|showteam|')


def resolved(log, side):
    """The reference log as player ``side`` (0/1) receives it."""
    out, i, owner = [], 0, f'p{side+1}'
    while i < len(log):
        if log[i].startswith('|split|'):
            out.append(log[i+1] if log[i][7:]==owner else log[i+2]); i += 3
        else:
            out.append(log[i]); i += 1
    return [x for x in out if not x.startswith(SKIP)]


def normalize(lines):
    return [x.replace('Pokémon', 'Pokemon').replace('Pok�mon', 'Pokemon') for x in lines if x and not x.startswith(SKIP)]


def rejects(pk, side, choice):
    try:
        pk.submit(side, choice); return False
    except ValueError:
        return True


def command(request, codes, pokemon):
    """Showdown choice string for a reference decision request and chosen codes (mirrors A.command)."""
    names = [p['ident'].split(': ',1)[1] for p in pokemon]
    parts = []
    for slot, code in enumerate(codes):
        a = next(x for x in request['slots'][slot] if x['code']==code)
        if a['kind']=='pass':
            parts.append('pass')
        elif a['kind']=='switch':
            parts.append(f'switch {names.index(a["roster_id"])+1}')
        else:
            parts.append(f'move {a["move_slot"]}' + (f' {a["target"]}' if a['target'] else '')
                         + ('' if a['mechanic']=='none' else f' {a["mechanic"]}'))
    return ', '.join(parts)


def play(ref, gid, teams, seed, mode, rng, cap=400):
    views = ref.call(ref.reset_operation(gid, teams, seed, information_mode=mode))['views']
    snap = ref.snapshot_trusted(gid)
    packed = [json.loads(l.split(' ', 2)[2])['team'] for l in snap['battle']['inputLog'] if l.startswith('>player')]
    pk = pikapro.Battle(FORMAT, packed, tuple(seed), players=['p1', 'p2'])
    report = {'seed':seed,'mode':mode,'boundaries':0,'request_mismatch':None,'log_mismatch':None,'phases':{},
              'rejections':0,'result':None}
    for _ in range(cap):
        snap = ref.snapshot_trusted(gid)
        terminal = any(v['request']['phase']=='terminal' for v in views)
        for s in (0, 1):
            mine = snap['requests'][s]; theirs = None if terminal else pk.request_json(s)
            theirs = json.loads(theirs) if theirs else None
            if (mine or None) != (theirs or None) and report['request_mismatch'] is None:
                report['request_mismatch'] = {'boundary':report['boundaries'],'side':s,'reference':mine,'pikapro':theirs}
            a, b = normalize(resolved(snap['battle']['log'], s)), normalize(pk.log(f'p{s+1}'))
            if a != b and report['log_mismatch'] is None:
                i = next((k for k,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))
                report['log_mismatch'] = {'boundary':report['boundaries'],'side':s,'index':i,
                                          'reference':a[i:i+3],'pikapro':b[i:i+3],'lengths':[len(a),len(b)]}
        if any(v['request']['phase']=='terminal' for v in views) or pk.over:
            break
        choices, strings = [None, None], [None, None]
        for s,v in enumerate(views):
            r = v['request']
            report['phases'][r['phase']] = report['phases'].get(r['phase'], 0)+1
            if not r['requires_action']:
                continue
            if r['phase']=='preview':
                order = rng.choice(r['preview_orders']); choices[s] = {'decision_id':r['decision_id'],'order':order}
                strings[s] = 'team ' + ''.join(str(int(x[1:])+1) for x in order)
            else:
                codes = rng.choice(r['legal_pairs']); choices[s] = {'decision_id':r['decision_id'],'codes':codes}
                strings[s] = command(r, codes, snap['requests'][s]['side']['pokemon'])
        result = ref.step(gid, choices)
        if not result['accepted']:
            report['rejections'] += 1
            side = result['rejection']['side']
            report.setdefault('rejected_on_pikapro', []).append(rejects(pk, side, strings[side]))
            views = result['views']; continue
        for s in (0, 1):
            if strings[s] is not None and rejects(pk, s, strings[s]) and report['request_mismatch'] is None:
                report['request_mismatch'] = {'boundary':report['boundaries'],'side':s,'pikapro_rejected':strings[s]}
        views = result['views']; report['boundaries'] += 1
    report['result'] = {'reference':[v['request']['phase'] for v in views],'pikapro_over':pk.over,'pikapro_winner':pk.winner}
    ref.call({'op':'close','id':gid})
    return report


def main(games=8, out=None):
    _,_,proposal,corpora = assets(open_corpora=True)
    build = archive.strict_json(archive.checked(proposal['build']))
    train = proposal['pool']['selected']['train']
    ref = ReferencePool(Path(build['engine_root']), Path(build['engine']['manifest_path']))
    rng = random.Random(20261125)
    reports = []
    try:
        for g in range(games):
            a,b = rng.sample(range(len(train)), 2)
            teams = [corpora['train'].runtime_team(train[a]), corpora['train'].runtime_team(train[b])]
            seed = [rng.randrange(65536) for _ in range(4)]
            r = play(ref, f'g{g}', teams, seed, ('cts','ots')[g%2], random.Random(g))
            reports.append(r)
            print(g, r['mode'], r['boundaries'], 'req', r['request_mismatch'] is None, 'log', r['log_mismatch'] is None,
                  r['phases'], r['rejections'], r['result'], flush=True)
    finally:
        ref.close()
    if out:
        Path(out).write_text(json.dumps(reports, indent=1, default=str))
    return reports


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 8, sys.argv[2] if len(sys.argv)>2 else None)
