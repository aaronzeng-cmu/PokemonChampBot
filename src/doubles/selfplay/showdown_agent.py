"""Play a frozen self-play policy over the actual Showdown protocol (roadmap milestone 7, local server first).

``PolicyHandler`` is a ``pikapro.showdown.BattleHandler``. Each battle room's protocol lines and ``|request|`` JSON
feed the project's own knowledge journal and request codec through ``scripts/pikapro_view_bridge.js``:
- the battle log is the room's battle lines (lobby, chat and timer lines removed);
- own live records come from the request, as a real client sees them (bench PP tracked from own moves);
- the opponent side gets no request and no records; its packed team in the bridge is a placeholder for the
  geometry helper only, because views never read the foe roster (privacy parity, milestone 1).
Views go through the same ``Projector`` and the policy picks a joint code; the codec turns it into ``/choose`` text.
Rejections (``[Invalid choice]``) are recorded and the next request is answered from the corrected view.
"""
from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Optional

import numpy as np

from .restricted_capability import require

SKIP = ('|init|', '|title|', '|j|', '|J|', '|l|', '|L|', '|n|', '|N|', '|c|', '|c:|', '|raw|', '|html|', '|uhtml|',
        '|uhtmlchange|', '|inactive|', '|inactiveoff|', '|request|', '|noinit|', '|deinit|', '|error|', '|bigerror|',
        '|popup|', '|chat|', '|join|', '|leave|', '|name|', '|timestamp|', '|tempnotify|', '|tempnotifyoff|')


def own_records(request, max_pp, used, maxhp):
    """Own members in the bridge's live-record schema, from the request (what the client sees)."""
    side = request['side']; force = request.get('forceSwitch') or []; active = request.get('active') or []; out = []
    slot = 0
    for p in side['pokemon']:
        rid = p['ident'].split(': ', 1)[1]; cond = p['condition'].split(' ')
        if cond[0] == '0':
            hp, top = 0, maxhp.get(rid, 0)
        else:
            hp, top = map(int, cond[0].split('/')); maxhp[rid] = top
        status = cond[1] if len(cond) > 1 and cond[1] != 'fnt' else ''
        a = None
        if p.get('active'):
            a = slot; slot += 1
        moves = []
        for j, mid in enumerate(p.get('moves', [])):
            if a is not None and a < len(active) and active[a] and j < len(active[a].get('moves', [])):
                m = active[a]['moves'][j]; moves.append({'id':mid,'pp':int(m.get('pp', 0)),'max_pp':int(m.get('maxpp', 0))})
            else:
                mp = max_pp.get((rid, mid), 0); moves.append({'id':mid,'pp':max(0, mp-used.get((rid, mid), 0)),'max_pp':mp})
        st = p.get('stats', {})
        out.append({'id':rid,'hp':hp,'maxhp':top,'status':status,'item':p.get('item', ''),'ability':p.get('ability') or p.get('baseAbility', ''),
                    'active_slot':a,'switch_flag':bool(a is not None and a < len(force) and force[a]),
                    'stats':{k:int(st.get(k, 0)) for k in ('atk','def','spa','spd','spe')},'moves':moves})
    return out


class PolicyHandler:
    """A pikapro.showdown BattleHandler for one frozen policy (``decide(actor) -> candidate index``)."""

    max_batch = 0

    def __init__(self, bridge, projector, decide, team_packed, placeholder_packed, format_id, dex, *, mode='cts', log=None):
        self.bridge, self.projector, self.decide = bridge, projector, decide
        self.team, self.placeholder, self.format_id, self.mode = team_packed, placeholder_packed, format_id, mode
        self.max_pp = {r['id']:r['max_pp'] for r in dex['moves']}; self.log = log if log is not None else []

    # -- BattleHandler contract -------------------------------------------------------
    def supports(self, format):
        return format.startswith(self.format_id)

    def open(self, room):
        reopened = getattr(room, 'state', None) is not None
        room.state = {'lines':[], 'sent':0, 'side':None, 'gid':f'{room.id}#{random.getrandbits(32):08x}', 'opened':False,
                      'request':None, 'ready':False, 'views':None, 'revisions':[0, 0], 'preview_done':False, 'used':{}, 'maxhp':{},
                      'answered':False, 'stats':{'decisions':0,'invalid':0,'unavailable':0,'reopened':reopened}}

    def feed(self, room, lines):
        """Each ``|request|`` arrives after the log lines it answers (observed on the pinned server for team preview,
        turn starts and forced switches), so a new request is actionable at once."""
        st = room.state; after = False
        for line in lines:
            if line.startswith('|request|'):
                body = line[len('|request|'):]
                if body:
                    st['request'] = json.loads(body); st['answered'] = False; after = False
                    # On this server (pinned commit) each request follows the log lines it answers, so it is actionable now.
                    st['ready'] = True; st.pop('retry', None)
                    if 'side' in st['request']:
                        st['side'] = int(st['request']['side']['id'][1])-1
                continue
            if line.startswith('|move|') and st['side'] is not None and line.split('|')[2].startswith(f'p{st["side"]+1}'):
                parts = line.split('|'); rid = parts[2].split(': ', 1)[1]; mid = ''.join(c for c in parts[3].lower() if c.isalnum())
                st['used'][(rid, mid)] = st['used'].get((rid, mid), 0)+1
            if not line or line.startswith(SKIP) or line == '|':
                continue
            st['lines'].append(line); after = True
        req = st['request']
        if req is None or st['side'] is None or not st['ready']:
            return False
        self._refresh(room)
        return not req.get('wait') and not st['answered']

    def error(self, room, message):
        st = room.state
        if message.startswith('[Invalid choice]'):
            st['stats']['invalid'] += 1; st['answered'] = False; st['retry'] = True; st['ready'] = True
        elif message.startswith('[Unavailable choice]'):
            st['stats']['unavailable'] += 1; st['retry'] = True
        self.log.append({'room':room.id,'error':message})

    async def choose(self, rooms):
        return [self._choose(r) for r in rooms]

    def close(self, room):
        st = getattr(room, 'state', None)
        if st and st['opened']:
            try:
                self.bridge.call({'op':'close','id':st['gid']})
            except Exception:
                pass

    def summary(self, room):
        return dict(room.state['stats']) if getattr(room, 'state', None) else {}

    # -- views and decisions ----------------------------------------------------------
    def _refresh(self, room):
        st = room.state; s = st['side']; req = st['request']
        if not st['opened']:
            packed = [self.team, self.placeholder] if s == 0 else [self.placeholder, self.team]
            preview = [l for l in st['lines'] if l.startswith('|poke|')]
            self.bridge.call({'op':'open','id':st['gid'],'format_id':self.format_id,'mode':'cts','packed':packed,
                              'sheet_lines':None,'preview_log':preview})
            st['opened'] = True
        records = own_records(req, {(r, m):self.max_pp.get(m, 0) for p in req['side']['pokemon']
                                    for r in [p['ident'].split(': ', 1)[1]] for m in p.get('moves', [])}, st['used'], st['maxhp'])
        tail = st['lines'][st['sent']:]; st['sent'] = len(st['lines'])
        st['ended'] = st.get('ended', False) or any(l.startswith('|win|') or l == '|tie' or l.startswith('|tie|') for l in tail)
        ended = st['ended']   # '|tier|...' must not count as '|tie'
        views = self.bridge.call({'op':'update','id':st['gid'],'raw_tail':tail,
                                  'requests':[req if i == s else None for i in (0, 1)],
                                  'live':[records if i == s else [] for i in (0, 1)],'ended':ended,'winner':None,
                                  'revisions':st['revisions'],'preview_done':st['preview_done']})['views']
        st['views'] = views

    def _choose(self, room):
        st = room.state; s = st['side']; view = st['views'][s]; r = view['request']
        if not r.get('requires_action'):
            return None
        actor = self.projector(view); k = int(self.decide(actor))
        choice = ({'decision_id':r['decision_id'],'order':r['preview_orders'][k]} if r['phase'] == 'preview'
                  else {'decision_id':r['decision_id'],'codes':r['legal_pairs'][k]})
        text = self.bridge.call({'op':'command','id':st['gid'],'side':s,'choice':choice})['command']
        st['answered'] = True; st['stats']['decisions'] += 1
        if r['phase'] == 'preview':
            st['preview_done'] = True
        st['revisions'][s] += 1
        self.log.append({'room':room.id,'phase':r['phase'],'decision_id':r['decision_id'],'choice':text})
        return text[len('/choose '):] if text.startswith('/choose ') else text
