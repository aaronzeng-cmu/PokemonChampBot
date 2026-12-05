"""Run P3BS actor views on Pikapro (roadmap milestone 1).

``PikaproGame`` wraps one ``pikapro.Battle``. Each player's raw view (observation and
decision request in the project's schemas) is built by ``scripts/pikapro_view_bridge.js``
from Pikapro's raw protocol log, its Showdown request JSON, its open team sheets and the
player's own live state. Views go through the same ``Projector`` as the reference engine.
Chosen joint codes become Showdown choice strings through the project's own command codec.
Revision counting and the preview flag mirror ``ReferenceBattle`` exactly.
"""
from __future__ import annotations

import json
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading

from .restricted_capability import ROOT, require

PACKAGE = ROOT/'tmp/vgc-reset-research-20261125/package'
WHEEL_SHA256 = '74ae6918a8935e245bc44a4d15b3796fc5629e8524cf0e13ade038477930363c'
BRIDGE = ROOT/'scripts/pikapro_view_bridge.js'
FORMAT = 'championsvgc'


def load_pikapro():
    try:
        import pikapro
    except ImportError:
        if PACKAGE.is_dir() and str(PACKAGE) not in sys.path:
            sys.path.insert(0, str(PACKAGE))
        import pikapro
    ver = str(getattr(pikapro, '__version__', '0.2.0'))
    require(ver.startswith(('0.2.', '0.3.')), f'Unexpected Pikapro version: {ver}')
    return pikapro


class ViewBridge:
    def __init__(self, engine_root, *, timeout=60):
        node = shutil.which('node'); require(node is not None, 'Node runtime unavailable')
        self.process = subprocess.Popen([node, str(BRIDGE), str(Path(engine_root).resolve())], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1)
        self.timeout, self._lines, self._stderr, self._lock = timeout, queue.Queue(), [], threading.Lock()

        def out():
            for line in self.process.stdout:
                self._lines.put(line)
            self._lines.put(None)

        def err():
            for line in self.process.stderr:
                self._stderr.append(line); del self._stderr[:-32]

        threading.Thread(target=out, daemon=True).start(); threading.Thread(target=err, daemon=True).start()

    def call(self, op):
        with self._lock:
            self.process.stdin.write(json.dumps({'operations':[op]}, separators=(',',':'))+'\n'); self.process.stdin.flush()
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty:
                self.close(); raise TimeoutError('Pikapro view bridge timeout') from None
            require(line is not None, 'Pikapro view bridge ended: '+''.join(self._stderr[-8:]))
            result = json.loads(line); require('error' not in result, str(result.get('error')))
            r = result['results'][0]
            if not r['ok']:
                raise ValueError(r['error'])
            return r['result']

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


STATUS = {'none':'','paralysis':'par','burn':'brn','poison':'psn','toxic':'tox','badpoison':'tox','sleep':'slp',
          'freeze':'frz','par':'par','brn':'brn','psn':'psn','tox':'tox','slp':'slp','frz':'frz'}


def state_status(value, to_id):
    """Pikapro spells statuses as names, some with turn counters: Sleep(turns=1), Freeze(turns=3), SleepTurns(2)."""
    key = to_id(str(value))
    for prefix, code in (('sleep','slp'),('freeze','frz'),('paralysis','par'),('burn','brn'),('badpoison','tox'),
                         ('toxic','tox'),('poison','psn')):
        if key.startswith(prefix):
            return code
    return STATUS.get(key, key)


def flag(value):
    """Pikapro reports an unset switch flag as the string ``'None'``."""
    return value not in (None, False, '', 'None', 'False', 'none')


def live_records(state, side, to_id, marked=frozenset(), request=None, current=True):
    """A player's own live members from Pikapro state, in the fields the reference reads."""
    s = state.sides[side]; out = []
    # Showdown derives each own member's request condition from its live status. Pikapro's requests match
    # the reference exactly, while its state export can lag or spell statuses differently (``SleepTurns(n)``).
    shown, in_slot = {}, set()
    for entry in ((request or {}).get('side') or {}).get('pokemon', []):
        parts = entry['condition'].split(' '); rid = entry['ident'].split(': ',1)[1]
        shown[rid] = parts[1] if len(parts)>1 and parts[1]!='fnt' else ''
        if entry.get('active'):
            in_slot.add(rid)
    for k,p in enumerate(s.team):
        slot = next((i for i,a in enumerate(s.active) if a==k), None)
        st = p.stats
        fainted = int(p.hp)==0
        rid = f'r{p.id}'
        # Fainted: 'fnt' once checkFainted has run; before that (a mid-turn interrupt) the pre-faint
        # status remains; once replaced, no status.
        if fainted:
            status = 'fnt' if rid in marked else (state_status(p.status, to_id) if rid in in_slot else '')
        else:
            # After the battle ends there is no current request; the live state carries the final status.
            status = shown[rid] if current and rid in shown else state_status(p.status, to_id)
        out.append({'id':f'r{p.id}','hp':int(p.hp),'maxhp':int(st.hp),'status':status,
                    'item':to_id(p.item or ''),'ability':to_id(p.ability or ''),'active_slot':slot,'switch_flag':flag(p.switch_flag),
                    'stats':{'atk':int(st.atk),'def':int(getattr(st,'def')),'spa':int(st.spa),'spd':int(st.spd),'spe':int(st.spe)},
                    'moves':[{'id':to_id(m.id),'pp':int(m.pp),'max_pp':int(m.max_pp)} for m in p.moves]})
    return out


class PikaproGame:
    """One Pikapro battle exposing reference-schema raw views and atomic joint steps."""

    def __init__(self, bridge, gid, packed, seed, mode):
        self.pk = load_pikapro(); self.bridge, self.gid, self.mode = bridge, gid, mode
        self.battle = self.pk.Battle(FORMAT, packed, tuple(seed), players=['p1','p2'])
        sheets = self.battle.open_team_sheets() if mode=='ots' else None
        self.rosters = bridge.call({'op':'open','id':gid,'format_id':_format_id(),'mode':mode,'packed':packed,
                                    'sheet_lines':sheets,'preview_log':self.battle.raw_log()})['rosters']
        self.revisions, self.preview_done, self.rewarded = [0,0], False, False
        self.marked = [set(),set()]
        self.corrected = {}
        self.sent = 0

    def snapshot(self, gid, seed=None):
        """An independent copy at this boundary under a new id (bridge journal cloned too).

        Without ``seed`` the copy shares this battle's future randomness; with one, its future
        chance comes from ``seed`` (Pikapro ``fork``). Call only after ``views`` at a boundary.
        """
        import copy
        clone = object.__new__(PikaproGame)
        clone.pk, clone.bridge, clone.gid, clone.mode, clone.rosters = self.pk, self.bridge, gid, self.mode, self.rosters
        clone.battle = self.battle.fork() if seed is None else self.battle.fork(tuple(int(x) for x in seed))
        require(clone.battle.event_count == self.sent == self.battle.event_count, 'Snapshot needs a viewed boundary')
        clone.revisions, clone.preview_done, clone.rewarded = list(self.revisions), self.preview_done, self.rewarded
        clone.marked = [set(m) for m in self.marked]; clone.corrected = copy.deepcopy(self.corrected)
        clone.sent = self.sent; clone.last_requests = copy.deepcopy(getattr(self, 'last_requests', [None, None]))
        self.bridge.call({'op':'clone','id':self.gid,'to':gid})
        return clone

    def _requests(self):
        out = []
        for s in (0,1):
            text = None if self.battle.over else self.battle.request_json(s)
            request = json.loads(text) if text else None
            # After a rejected choice reveals a hidden disable, Showdown's corrected request marks the move
            # disabledSource "". Pikapro marks it disabled without that key. Ordinary requests already agree.
            if s in self.corrected:
                before = self.corrected[s].get('active') or []
                for i,active in enumerate((request or {}).get('active') or []):
                    old = (before[i] or {}).get('moves', []) if i<len(before) else []
                    for j,move in enumerate((active or {}).get('moves', [])):
                        newly = move.get('disabled') is True and not (j<len(old) and old[j].get('disabled') is True)
                        if newly and 'disabledSource' not in move:
                            move['disabledSource'] = ''
            out.append(request)
        return out

    def _mark_fainted(self, requests):
        """Track Showdown's checkFainted, which sets a fainted member's status to 'fnt' while it holds a slot.

        It runs whenever the action queue empties. It does not run at a mid-turn interrupt (a forced
        switch of a member that is still standing) or after the battle ends. The status clears when the
        member leaves its slot.
        """
        members = [((r or {}).get('side') or {}).get('pokemon', []) for r in requests]
        for s,(r,team) in enumerate(zip(requests, members)):
            if r is not None:
                self.marked[s] &= {p['ident'].split(': ',1)[1] for p in team if p.get('active')}
        interrupted = any(r and r.get('forceSwitch') and any(f and not p['condition'].endswith(' fnt')
                          for f,p in zip(r['forceSwitch'], team)) for r,team in zip(requests, members))
        if not self.battle.over and not interrupted:
            for s,team in enumerate(members):
                self.marked[s] |= {p['ident'].split(': ',1)[1] for p in team if p.get('active') and p['condition'].endswith(' fnt')}

    def views(self):
        winner = None if self.battle.winner is None else f'p{self.battle.winner+1}'
        requests = self._requests()
        self._mark_fainted(requests)
        self.last_requests = [r if r is not None else old for r,old in zip(requests, getattr(self,'last_requests',[None,None]))]
        state = self.battle.state()
        # raw_log(start) counts events, not lines.
        tail = self.battle.raw_log(self.sent); self.sent = self.battle.event_count
        return self.bridge.call({'op':'update','id':self.gid,'raw_tail':tail,'requests':requests,
                                 'live':[live_records(state, s, self.pk.to_id, self.marked[s], self.last_requests[s], requests[s] is not None)
                                         for s in (0,1)],
                                 'ended':bool(self.battle.over),'winner':winner,'revisions':self.revisions,
                                 'preview_done':self.preview_done})['views']

    def menus(self):
        """Our legal joint menu per side (call after ``views``) and Pikapro's own legal choices."""
        ours = [self.bridge.call({'op':'menu','id':self.gid,'side':s}) for s in (0,1)]
        engine = [[] if self.battle.over or self.battle.request_kind(s)=='wait' else [str(c) for c in self.battle.legal_choices(s)]
                  for s in (0,1)]
        return ours, engine

    def step(self, choices):
        """Submit both wire choices; returns (accepted, rejected_side, rewards)."""
        views = self.views(); phases = [v['request']['phase'] for v in views]
        attempt = [None if self.battle.over else json.loads(self.battle.request_json(s) or 'null') for s in (0,1)]
        strings = [None if c is None else self.bridge.call({'op':'command','id':self.gid,'side':s,'choice':c})['command']
                   for s,c in enumerate(choices)]
        for s,text in enumerate(strings):
            if text is None:
                continue
            try:
                self.battle.submit(s, text)
            except ValueError:
                self.revisions[s] += 1; self.corrected[s] = attempt[s] if s not in self.corrected else self.corrected[s]
                return False, s, (0,0)
        self.preview_done = self.preview_done or 'preview' in phases
        self.revisions = [r+1 for r in self.revisions]; self.corrected = {}
        rewards = (0,0)
        if self.battle.over and not self.rewarded:
            value = 0 if self.battle.winner is None else (1 if self.battle.winner==0 else -1)
            rewards = (value,-value); self.rewarded = True
        return True, None, rewards


def _format_id():
    from config.regulation import REGULATION
    return REGULATION.doubles_format


class PikaproReferencePool:
    """Drop-in for ``ReferencePool``'s reset/step/close protocol, backed by Pikapro battles.

    Teams are packed by the pinned engine exactly as ``ReferenceBattle`` packs them, so roster ids
    and sets match. Rejections and completed-turn counts follow the reference bridge.
    """

    def __init__(self, engine_root):
        self.bridge = ViewBridge(engine_root); self.games = {}
        self.metrics = {'steps':0,'step_seconds':0.,'view_seconds':0.}

    @staticmethod
    def reset_operation(env_id, teams, seed, *, information_mode='cts'):
        return {'op':'reset','id':env_id,'teams':teams,'seed':seed,'information_mode':information_mode}

    def call(self, op):
        if op['op']=='reset':
            require(op['id'] not in self.games, 'Environment id already exists')
            packed = self.bridge.call({'op':'pack','format_id':_format_id(),'teams':op['teams']})['packed']
            game = PikaproGame(self.bridge, op['id'], packed, op['seed'], op['information_mode'])
            self.games[op['id']] = game
            return {'views':game.views()}
        if op['op']=='close':
            if self.games.pop(op['id'], None) is not None:
                self.bridge.call({'op':'close','id':op['id']})
            return {'closed':True}
        if op['op']=='view':
            return self.games[op['id']].views()[op['side']]
        raise ValueError('Unsupported Pikapro pool operation: '+str(op.get('op')))

    def step(self, env_id, choices):
        import time
        game = self.games[env_id]; turn = game.battle.turn; start = time.perf_counter()
        accepted, side, rewards = game.step(choices)
        middle = time.perf_counter(); views = game.views()
        self.metrics['steps'] += 1; self.metrics['step_seconds'] += middle-start; self.metrics['view_seconds'] += time.perf_counter()-middle
        if not accepted:
            return {'accepted':False,'rejection':{'side':side,'error':'Pikapro rejected the choice'},'views':views,
                    'rewards':[0,0],'completed_turns':0}
        completed = 1 if turn>=1 and (game.battle.turn>turn or game.battle.over) else 0
        return {'accepted':True,'views':views,'rewards':list(rewards),'completed_turns':completed}

    def close(self):
        self.bridge.close()


def pikapro_tactical_pool(m, pin, corpora, *, purpose='train', optimized=True):
    """A ``TacticalPool`` whose battles run on Pikapro instead of the pinned reference engine."""
    from .tactical_protocol import TacticalPool
    pool = TacticalPool(m, pin, corpora, purpose=purpose, optimized=optimized)
    build = json.loads(Path(m['build']['path']).read_text()) if isinstance(m.get('build'), dict) else None
    engine_root = build['engine_root'] if build else None
    pool.adapter.pool.close()
    pool.adapter.pool = PikaproReferencePool(engine_root)
    pool.engine = 'pikapro-0.2.0'
    return pool
