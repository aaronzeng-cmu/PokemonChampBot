"""Live Showdown protocol BattleHandler for the Milestone 6 confirmed NativeSlotPolicyV2 release."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import numpy as np
import torch

from .restricted_capability import require


class SlotV2ShowdownHandler:
    """pikapro.showdown BattleHandler driving frozen NativeSlotPolicyV2 directly from ChannelSession."""

    max_batch = 0

    def __init__(self, model, layout, team_packed: str, format_id: str, username: str, *,
                 seed: int = 1, log: list | None = None):
        self.model = model
        self.layout = layout
        self.team = team_packed
        self.format_id = format_id
        self.username = username
        self.seed = seed
        self.device = next(model.parameters()).device
        self.log = log if log is not None else []
        self.opens: dict[str, int] = {}

    def supports(self, format_name: str) -> bool:
        return format_name.startswith(self.format_id)

    def open(self, room) -> None:
        from .md_channel_session import open_channel_session

        self.opens[room.id] = self.opens.get(room.id, 0) + 1
        reopened = getattr(room, 'state', None) is not None
        prev_stats = dict(room.state['stats']) if reopened else {
            'decisions': 0, 'invalid': 0, 'unavailable': 0, 'reopened': False, 'decision_seconds': []
        }
        prev_stats['reopened'] = reopened
        session = open_channel_session(self.format_id, masks='joint', username=self.username, team=self.team)
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        room.state = {
            'session': session,
            'rng': rng,
            'request': None,
            'answered': False,
            'stats': prev_stats,
        }

    def feed(self, room, lines: list[str]) -> bool:
        st = room.state
        session = st['session']
        for line in lines:
            if line.startswith('|request|'):
                body = line[len('|request|'):]
                if body:
                    st['request'] = json.loads(body)
                    st['answered'] = False
                    session.feed(line)
                continue
            session.feed(line)
        req = st['request']
        if req is None or req.get('wait') or st['answered']:
            return False
        return bool(session.needs_action)

    def error(self, room, message: str) -> None:
        st = room.state
        if message.startswith('[Invalid choice]'):
            st['stats']['invalid'] += 1
            st['answered'] = False
        elif message.startswith('[Unavailable choice]'):
            st['stats']['unavailable'] += 1
            st['answered'] = False
        self.log.append({'room': room.id, 'error': message})

    async def choose(self, rooms):
        return [self._choose(r) for r in rooms]

    def close(self, room) -> None:
        pass

    def summary(self, room) -> dict[str, Any]:
        return dict(room.state['stats']) if getattr(room, 'state', None) else {}

    def _choose(self, room) -> str | None:
        st = room.state
        session = st['session']
        req = st['request']
        if req is None or req.get('wait') or not session.needs_action:
            return None
        require(not session.error and not session.unknown_names,
                f'ChannelSession error on {room.id}: err={session.error} unknown={session.unknown_names}')
        t0 = time.perf_counter()
        obs = self.layout.encode(session.obs, session.view)
        mask = session.mask.copy()
        # Guard forced switches: disallow double-pass when Showdown requires a switch.
        if req.get('forceSwitch'):
            space = session.view.space
            double_pass = space.joint_index([space.pass_index, space.pass_index])
            if mask[double_pass] and int(mask.sum()) > 1:
                mask[double_pass] = False
        require(bool(mask.any()), f'No legal action in ChannelSession mask on {room.id}')
        with torch.no_grad():
            logs, val = self.model(
                torch.as_tensor(obs[None, :], device=self.device),
                torch.as_tensor(mask[None, :], device=self.device),
            )
            action = int(torch.multinomial(logs[0].exp(), 1, generator=st['rng']))
        command = session.choice(action)
        elapsed = time.perf_counter() - t0
        st['answered'] = True
        st['stats']['decisions'] += 1
        st['stats']['decision_seconds'].append(elapsed)
        phase = 'preview' if req.get('teamPreview') else ('forceSwitch' if req.get('forceSwitch') else 'move')
        self.log.append({
            'room': room.id,
            'phase': phase,
            'choice': command,
            'log_prob': float(logs[0, action]),
            'value': float(val[0]),
            'ms': 1000.0 * elapsed,
        })
        return command[len('/choose '):] if command.startswith('/choose ') else command


class HookedSlotV2Handler(SlotV2ShowdownHandler):
    """SlotV2ShowdownHandler with fault-injection hooks for robustness testing."""

    def __init__(self, *args, action: str | None = None, at: int = 2, stall: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.action = action
        self.at = at
        self.stall = stall
        self.client = None
        self.fired: list = []

    async def choose(self, rooms):
        out = []
        for room in rooms:
            n = room.state['stats']['decisions']
            if self.action == 'stall' and n == self.at and not self.fired:
                self.fired.append(('stall', room.id, time.time()))
                await asyncio.sleep(self.stall)
            if self.action == 'forfeit' and n == self.at and not self.fired:
                self.fired.append(('forfeit', room.id, time.time()))
                await self.client.send('/forfeit', room.id)
                out.append(None)
                continue
            out.append(self._choose(room))
            if self.action == 'reconnect' and room.state['stats']['decisions'] == self.at and not self.fired:
                ws = self.client._ws
                self.fired.append(('reconnect', room.id, time.time(), ws is not None))
                if ws is not None:
                    asyncio.ensure_future(ws.close())
        return out
