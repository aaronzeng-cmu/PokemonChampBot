"""Restricted, transactional native environment with learner-only return values.

No reference simulator, archived transitions, RNG controls, diagnostic patches or
trusted exports participate in rollouts. Historical diagnostic wrappers remain
unchanged; composition preserves their artifact/schema guards.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass, field, replace
import json
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from .actions import SemanticAction
from .battle import BattleChoice
from .general_observation import GeneralActorView
from .gen5 import NativeGen5Pool
from .restricted_capability import RestrictedCapability, require
from .restricted_admission import RestrictedAdmission


@dataclass(frozen=True)
class JointChoice:
    ticket: str
    side: int
    revision: int
    phase: str
    candidate: int


@dataclass(frozen=True)
class LearnerView:
    """Only actor is passed to a policy; other fields are submission tickets."""
    actor: GeneralActorView
    episode: str
    side: int
    ticket: str

    @property
    def action_count(self):
        return len(self.actor.preview_orders if self.actor.phase == 'preview' else self.actor.pairs)

    def select(self, candidate):
        require(type(candidate) is int and 0 <= candidate < self.action_count, 'Invalid legal candidate index')
        return JointChoice(self.ticket, self.side, self.actor.revision, self.actor.phase, candidate)


@dataclass(frozen=True)
class StepResult:
    views: tuple[LearnerView, LearnerView]
    rewards: tuple[int, int]
    terminated: bool
    truncated: bool
    terminal_reason: str | None
    cutoff_reason: str | None = None


@dataclass(frozen=True)
class OwnedSnapshot:
    """Opaque orchestration capability; contains no native pointer/state."""
    token: str


@dataclass(frozen=True)
class _Episode:
    token: str
    actors: tuple[GeneralActorView, GeneralActorView]
    truncated: bool = False
    steps: int = 0
    uid: str = field(default_factory=lambda: uuid4().hex)


def immutable_actor(actor):
    """Detached bytes-backed arrays cannot be made writeable by the consumer."""
    def frozen(array):
        return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
    return GeneralActorView(MappingProxyType({k:frozen(v) for k,v in actor.observation.items()}),
        actor.phase, actor.revision, frozen(actor.pairs), frozen(actor.preview_orders), actor.schema)


def decode_pair(actor, codes):
    """Request-relative action codes -> the frozen four-field native ABI.

    A request-slot-1 Struggle command uses native slot4, as identified only by
    the actor's own request. No opponent/private roster lookup is used.
    """
    menu = json.loads(actor.observation['context'].tobytes())['own_menu']
    result = []
    for slot, code in enumerate(codes):
        action = SemanticAction.decode(code, slot)
        if action.kind == 'pass':
            row = {'kind':0, 'slot':0, 'target':0, 'mega':0}
        elif action.kind == 'switch':
            row = {'kind':2, 'slot':int(action.roster_id[1:]), 'target':0, 'mega':0}
        else:
            require(action.mechanic in ('none', 'mega'), 'Mechanic outside the certified native ABI')
            struggle = bool(menu and menu[slot] and len(menu[slot].get('moves', [])) == 1
                            and menu[slot]['moves'][0]['id'] == 'struggle')
            row = {'kind':1, 'slot':4 if struggle else action.move_slot-1,
                   'target':action.target, 'mega':int(action.mechanic == 'mega')}
        result.append(row)
    return result


class RestrictedTrainingPool:
    def __init__(self, capability: RestrictedCapability, width=2, *, admission=None):
        require(type(width) is int and 1 <= width <= 4095, 'Invalid restricted pool width')
        capability.guard()
        self._capability = capability
        require(admission is None or type(admission) is RestrictedAdmission, 'Explicit restricted admission required')
        self._admission=admission
        if admission is not None:admission.guard(capability)
        self.width = width
        # One private slot stages resets/restores before committing a target.
        self._backend = NativeGen5Pool(capability.build_path, width=width+1)
        self._episodes = [None]*width
        self._snapshots = {}
        self._closed = False
        self._actor_buffer = (C.c_uint8 * 65536)()

    def _index(self, index):
        require(not self._closed and type(index) is int and 0 <= index < self.width, 'Invalid or closed environment')

    def _episode(self, index):
        self._index(index)
        require(self._episodes[index] is not None, 'Environment has not been reset')
        return self._episodes[index]

    def _guard(self):
        self._capability.guard()
        if self._admission is not None:self._admission.guard(self._capability)

    def _read(self, index):
        actors = tuple(self._actor(index, side) for side in range(2))
        require(actors[0].revision == actors[1].revision, 'Native side revisions disagree')
        require(all(a.phase in ('preview','move','pivot','replacement','wait','terminal') for a in actors),
                'Native decision phase outside the certificate')
        return actors

    def _actor(self, index, side):
        # The immutable ABI writes the required length even on insufficient
        # capacity (code2). Reuse capacity to avoid rendering each full actor
        # twice just to ask for its size. No truncation or omitted context.
        written = C.c_size_t()
        code = self._backend.lib.ppv_json(self._backend.handle,index,side,1,
            self._actor_buffer,len(self._actor_buffer),C.byref(written))
        if code == 2 and written.value > len(self._actor_buffer):
            self._actor_buffer = (C.c_uint8 * written.value)()
            code = self._backend.lib.ppv_json(self._backend.handle,index,side,1,
                self._actor_buffer,len(self._actor_buffer),C.byref(written))
        self._backend._error(code)
        require(written.value <= len(self._actor_buffer), 'Native actor exceeded output capacity')
        data = json.loads(C.string_at(self._actor_buffer,written.value))
        arrays = {k:np.array(v,dtype=np.uint8 if k=='context' else np.int32)
                  for k,v in data['observation'].items()}
        return GeneralActorView(arrays,data['phase'],data['revision'],
            np.array(data['pairs'],dtype=np.int32),np.array(data['preview_orders'],dtype=np.int32),data['schema'])

    def _views(self, episode):
        return tuple(LearnerView(immutable_actor(actor), episode.uid, side, episode.token)
                     for side, actor in enumerate(episode.actors))

    def views(self, index):
        return self._views(self._episode(index))

    def reset_validation(self, index, team_ids, seed, *, information_mode='cts', permutations=None,
                         opponent_pool=None):
        self._index(index)
        self._guard()
        teams = self._capability.validate_reset(team_ids, information_mode, opponent_pool)
        require(type(seed) is list and len(seed) == 4
                and all(type(v) is int and 0 <= v < 65536 for v in seed), 'Four explicit 16-bit seed words required')
        orders = [list(range(6)),list(range(6))] if permutations is None else permutations
        require(type(orders) is list and len(orders) == 2 and all(type(xs) is list
                and all(type(v) is int for v in xs) and sorted(xs) == list(range(6)) for xs in orders),
                'Two complete roster permutations required')
        stage = self.width
        # Legacy coupling seed is unused once Gen5 is enabled. Do not expose a
        # second gameplay RNG stream or silently permit legacy operation.
        self._backend.reset_preview_diagnostic(stage, seed, 0, teams, orders, information_mode)
        self._backend.enable_gen5_diagnostic(stage)
        episode = _Episode(uuid4().hex, self._read(stage))
        views = self._views(episode)
        snap = self._backend.snapshot_trusted(stage)
        try:
            self._backend.restore_trusted(index, snap)
        finally:
            self._backend.free_snapshot(snap)
        self._episodes[index] = episode
        return views

    def reset_training(self, *args, **kwargs):
        self._capability.require_training(self._admission)
        return self.reset_validation(*args,**kwargs)

    def step(self, index, choices):
        episode = self._episode(index)
        self._guard()
        require(not episode.truncated, 'Administrative cutoff requires reset or owned restore')
        require(not all(a.phase == 'terminal' for a in episode.actors), 'Cannot step a terminal environment')
        require(type(choices) is list and len(choices) == 2, 'Two side positions required; waits must be None')
        selected = []
        for side, (actor, choice) in enumerate(zip(episode.actors, choices, strict=True)):
            candidates = actor.preview_orders if actor.phase == 'preview' else actor.pairs
            if not len(candidates):
                require(choice is None, 'Waiting side must supply None')
                selected.append(None)
                continue
            require(type(choice) is JointChoice and type(choice.side) is int and choice.side == side
                    and choice.ticket == episode.token and type(choice.revision) is int
                    and choice.revision == actor.revision and choice.phase == actor.phase,
                    'Stale, foreign or wrong-side choice')
            require(type(choice.candidate) is int and 0 <= choice.candidate < len(candidates), 'Invalid legal candidate index')
            selected.append(candidates[choice.candidate].tolist())
        preview = episode.actors[0].phase == 'preview'
        require(not preview or episode.actors[1].phase == 'preview' and all(x is not None for x in selected),
                'Both preview choices are required')
        if preview:
            payload = (C.c_uint32*8)(*(selected[0]+selected[1]))
        else:
            rows = []
            for actor, pair in zip(episode.actors, selected, strict=True):
                rows.extend(decode_pair(actor,pair) if pair is not None else
                            [{'kind':0,'slot':0,'target':0,'mega':0}]*2)
            payload = (BattleChoice*4)()
            for native, row in zip(payload, rows, strict=True):
                for key, value in row.items():
                    setattr(native,key,value)
        snap = self._backend.snapshot_trusted(index)
        try:
            function = self._backend.lib.ppv_select if preview else self._backend.lib.ppv_step
            self._backend._error(function(self._backend.handle,index,payload,episode.actors[0].revision))
            actors = self._read(index)
            rewards = tuple(self._backend.rewards_diagnostic(index))
            terminal = all(a.phase == 'terminal' for a in actors)
            require(terminal or rewards == (0,0), 'Nonterminal reward is forbidden')
            require(rewards[0] == -rewards[1] and all(r in (-1,0,1) for r in rewards), 'Invalid terminal reward')
            updated = replace(episode, actors=actors, steps=episode.steps+1)
            result = StepResult(self._views(updated), rewards, terminal, False,
                                'battle-ended' if terminal else None)
        except BaseException:
            self._backend.restore_trusted(index,snap)
            raise
        finally:
            self._backend.free_snapshot(snap)
        self._episodes[index] = updated
        return result

    def administrative_cutoff(self, index, reason):
        episode = self._episode(index)
        self._guard()
        require(type(reason) is str and bool(reason.strip()), 'Explicit cutoff reason required')
        require(not episode.truncated and not all(a.phase == 'terminal' for a in episode.actors),
                'Only a live uncensored episode may be cut off')
        result = StepResult(self._views(episode), (0,0), False, True, None, reason)
        self._episodes[index] = replace(episode, truncated=True)
        return result

    def snapshot_trusted(self, index):
        episode = self._episode(index)
        self._guard()
        token = uuid4().hex
        self._snapshots[token] = (self._backend.snapshot_trusted(index), episode, index)
        return OwnedSnapshot(token)

    def restore_trusted(self, index, snapshot):
        self._index(index)
        self._guard()
        require(type(snapshot) is OwnedSnapshot and snapshot.token in self._snapshots,
                'Snapshot is foreign, released or not owned')
        native, original, origin = self._snapshots[snapshot.token]
        self._backend.restore_trusted(self.width,native)
        episode = replace(original, token=uuid4().hex, actors=self._read(self.width),
                          uid=original.uid if origin == index else uuid4().hex)
        views = self._views(episode)
        self._backend.restore_trusted(index,native)
        self._episodes[index] = episode
        return views

    def release_snapshot(self, snapshot):
        require(not self._closed and type(snapshot) is OwnedSnapshot and snapshot.token in self._snapshots,
                'Snapshot is foreign, released or not owned')
        native, _, _ = self._snapshots.pop(snapshot.token)
        self._backend.free_snapshot(native)

    def close(self):
        if not self._closed:
            for token in list(self._snapshots):
                self.release_snapshot(OwnedSnapshot(token))
            self._backend.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
