"""Bot inference must run on one long-lived thread.

The HTTP server handles each request on a new thread; calling torch from a fresh thread every turn kept
~30 MB per game of per-thread scratch memory alive (found by a load test on 2026-12-10).
"""
from __future__ import annotations

from pathlib import Path
import threading

from src.doubles.exhibition.service import ExhibitionConfig, ExhibitionService


def test_bot_decisions_from_many_request_threads_share_one_inference_thread(tmp_path: Path):
    svc = ExhibitionService(ExhibitionConfig(db_path=tmp_path / 't.sqlite', pool_size=6, device='cpu',
                                             allow_test_controls=True))
    seen: set[str] = set()
    original = svc._bot_choose_on_infer_thread

    def spy(room):
        seen.add(threading.current_thread().name)
        return original(room)

    svc._bot_choose_on_infer_thread = spy
    try:
        team = svc.pool[0]['team_id']
        res = svc.create_battle(human_team_id=team, sheet_mode='ots', is_test=True, seed=[1, 2, 3, 4], bot_policy_seed=5)
        token, battle = res['player_token'], res['battle']

        def call(fn, *args, **kwargs):
            out = {}
            worker = threading.Thread(target=lambda: out.setdefault('r', fn(*args, **kwargs)))
            worker.start()
            worker.join()
            return out['r']

        battle = call(svc.submit_action, battle['battle_id'], token, decision_id=battle['ui']['decision_id'], order=[0, 1, 2, 3])
        for _ in range(3):
            if battle['status'] != 'active':
                break
            battle = call(svc.submit_action, battle['battle_id'], token, decision_id=battle['ui']['decision_id'], command_index=0)
        assert seen, 'the bot never decided'
        assert len(seen) == 1 and next(iter(seen)).startswith('exhibition-infer'), seen
    finally:
        svc.close()
