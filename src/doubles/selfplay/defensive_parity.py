"""Replay the archived Imprison request prefix through one committed turn."""
from copy import deepcopy
from types import SimpleNamespace

import torch

from . import archival_contract as archive, rollout_storage
from .campaign_preparation import binding
from .diverse_projector import Projector
from .diverse_scope import SplitCorpus
from .provenance import digest
from .restricted_capability import ROOT, require
from .restricted_collector import PolicyDecision
from .smoke_ppo import state_hash
from .tactical_corrections import CorrectionAdapter, CorrectionSession

FIXTURE_ROOT = ROOT / 'tmp/selfplay-p3br-integration-02'
FIXTURE_SHA = 'cb3eed353ccca9c71e5550ffbf0671c382d569c4135c645fbac19cdf26fffca9'


def fixture_pin():
    manifest = FIXTURE_ROOT / 'run-manifest.json'
    archive.checked({'path': str(manifest), 'sha256': FIXTURE_SHA})
    return binding(manifest)


def load_fixture(pin):
    historical = archive.envelope(archive.checked(pin))
    saved = archive.manifest(archive.checked(historical['real_request_correction_checkpoint']))
    state = torch.load(archive.checked(saved['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state_hash(state) == saved['state_sha256'], 'Archived correction checkpoint changed')
    collector = rollout_storage.loads(bytes(state['collector'].tolist()))
    require(len(collector['sessions']) == 1 and not collector['completed'], 'Expected one unfinished correction')
    session = collector['sessions'][0]['state']
    require('correction_side' in session['history'][-1], 'Correction must end the frozen prefix')
    basis = archive.envelope(archive.checked(historical['basis']))
    corpus = basis['pool']['corpora']['final']
    build_path = archive.checked(basis['build'])
    build = archive.envelope(build_path)
    return session, build_path, SplitCorpus(archive.checked(corpus), corpus['sha256'],
                                             build['engine']['tree_sha256'], 'final')


def correction_prefix(archive_state, build_path, corpus, *, optimized):
    # Isolated regression using two already exposed teams from the archived
    # fixture. No policy, terminal score, or episode enters the pilot.
    def validate(team_ids, mode):
        require(team_ids == archive_state['team_ids'] and mode == archive_state['spec']['mode'],
                'Fixture team/mode changed')

    adapter = CorrectionAdapter(SimpleNamespace(
        _corpus=corpus, build_path=build_path, validate_reset=validate))
    try:
        if optimized:
            projector = Projector(adapter.dex)

            def read(index, views):
                adapter.actors[index] = tuple(projector(v) for v in views)
                return adapter.views(index)

            adapter._read = read
        session = CorrectionSession.recover(adapter, 0, archive_state)
        saved = deepcopy(session.state())
        boundary = len(session.history) - 1
        side = session.history[-1]['correction_side']
        held = session.held[1-side]
        requests = session.requests()
        require(len(requests) == 1 and requests[0][0][1] == side and held is not None
                and session.history[-1]['decisions'][1-side]['candidate'] == held.candidate,
                'The held choice was requested/resampled')
        require(session.pending[1-side] is None or session.pending[1-side]['boundary'] < boundary,
                'Rejected request credited the other player')
        correction = session.history[-1]
        require(correction['rewards'] == [0, 0] and correction['before'][1-side] == correction['after'][1-side],
                'Request correction changed reward or the other actor')
        replacement = PolicyDecision(0, 0., 0., session.version[side])
        accepted = session.advance(session.staged_decisions({requests[0][0]: replacement}))
        require('correction_side' not in accepted and session.game is None and session.held == [None, None]
                and accepted['decisions'][1-side] == correction['decisions'][1-side]
                and session.pending[1-side]['boundary'] == boundary + 1,
                'Held choice did not commit exactly once on the next turn')
        return saved, {
            'held_choice': accepted['decisions'][1-side], 'rejected_side': side,
            'prefix_sha256': digest(saved), 'post_commit_sha256': digest(session.state()),
            'reference_boundaries': len(session.history), 'committed_event': accepted,
        }
    finally:
        adapter.close()
