"""Minimize the first Pikapro/reference engine divergence found by milestone 1 lockstep play.

Replays the 2-boundary prefix (training teams 19 and 2, closed sheets, seed 3304,37337,23178,10807),
then re-rolls the diverging turn under many RNG seeds on both engines and compares the sets of
Flare Blitz damage values into Sinistcha.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.pikapro_env import PikaproGame, ViewBridge  # noqa: E402
from src.doubles.selfplay.pikapro_parity import random_chooser  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.reference_env import ReferencePool  # noqa: E402

TEAMS, SEED, MODE = (19, 2), [3304, 37337, 23178, 10807], 'cts'


def damage(lines):
    for i,l in enumerate(lines):
        if l.startswith('|move|p2b: r4|Flare Blitz|p1b: r2'):
            hit = next(x for x in lines[i+1:] if x.startswith('|-damage|p1b: r2|'))
            return 178-int(hit.split('|')[3].split('/')[0])


def main(trials=200):
    _,_,proposal,corpora = assets(open_corpora=True)
    build = archive.strict_json(archive.checked(proposal['build'])); train = proposal['pool']['selected']['train']
    teams = [corpora['train'].runtime_team(train[k]) for k in TEAMS]
    ref = ReferencePool(Path(build['engine_root']), Path(build['engine']['manifest_path']))
    result = {}
    with ViewBridge(build['engine_root']) as bridge:
        views = ref.call(ref.reset_operation('m', teams, SEED, information_mode=MODE))['views']
        snap = ref.snapshot_trusted('m')
        packed = [json.loads(l.split(' ',2)[2])['team'] for l in snap['battle']['inputLog'] if l.startswith('>player')]
        game = PikaproGame(bridge, 'm', packed, SEED, MODE); choose = random_chooser(random.Random(2)); script = []
        for _ in range(2):
            c = choose(views); script.append(c); views = ref.step('m', c)['views']; game.step(c)
        root = ref.snapshot_trusted('m'); final = choose(views); game.views()
        strings = [None if ch is None else bridge.call({'op':'command','id':'m','side':s,'choice':ch})['command']
                   for s,ch in enumerate(final)]
        result['commands'] = strings
        result['script'] = script+[final]
        start = len(root['battle']['log'])
        ref_values, pk_values = Counter(), Counter()
        for t in range(trials):
            prng = ','.join(str(random.Random(t).randrange(65536)) for _ in range(4))
            ref.restore_trusted('m', root | {'battle':root['battle'] | {'prng':prng}})
            ref.step('m', final)
            ref_values[damage(ref.snapshot_trusted('m')['battle']['log'][start:])] += 1
            fork = game.battle.fork(tuple(int(x) for x in prng.split(',')))
            for s,text in enumerate(strings):
                if text is not None:
                    fork.submit(s, text)
            pk_values[damage(fork.log('p1'))] += 1
        result['reference'] = dict(sorted(ref_values.items(), key=lambda x:(x[0] is None, x[0])))
        result['pikapro'] = dict(sorted(pk_values.items(), key=lambda x:(x[0] is None, x[0])))
    ref.close()
    return result


if __name__ == '__main__':
    r = main()
    print(json.dumps(r, indent=1, default=str)[:3000])
