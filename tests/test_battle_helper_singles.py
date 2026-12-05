"""Singles format routing and a real one-on-one Champions calculation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from config.regulation import REGULATION
from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.engine import ChampionsEngine, EngineUnavailable
from src.battle_helper.formats import format_from_specs
from src.battle_helper.observation_adapter import DirectStreamSnapshotAdapter
from src.battle_helper.service import BattleHelperService
from src.battle_helper.spec import snapshot_from_spec


def test_auto_format_rejects_mixed_and_mismatched_replays():
    singles = {"format_id": REGULATION.singles_format}
    doubles = {"format_id": REGULATION.doubles_format}
    assert format_from_specs((singles,)) == REGULATION.singles_format
    assert format_from_specs((doubles,)) == REGULATION.doubles_format
    with pytest.raises(ValueError, match="mix"):
        format_from_specs((singles, doubles))
    with pytest.raises(ValueError, match="conflicts"):
        format_from_specs((singles,), requested="doubles")


def test_direct_packet_switches_to_declared_format():
    try:
        dex = get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))
    packet = {"schema_version": 1, "sequence": 1, "lifecycle_epoch": 1,
              "format_id": REGULATION.singles_format, "source_time_ns": 100,
              "actives": {"us": {"A": {"species": "Kingambit"}},
                          "them": {"A": {"species": "Rillaboom"}}}}
    adapter = DirectStreamSnapshotAdapter(lambda: packet, dex, clock=lambda: 100)
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.format_id == REGULATION.singles_format
    assert adapter.dex.format_id == REGULATION.singles_format


def test_singles_engine_uses_singles_dex_and_no_doubles_team_prior():
    if shutil.which("node") is None:
        pytest.skip("Node is unavailable")
    try:
        dex = get_dex(format_id=REGULATION.singles_format)
        engine = ChampionsEngine(format_id=dex.format_id)
    except (DexUnavailable, EngineUnavailable) as exc:
        pytest.skip(str(exc))
    try:
        path = Path(__file__).parent / "fixtures/battle_helper/board_reg_mc_turn4.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        spec.update(format_id=REGULATION.singles_format, battle_id="singles_engine_check")
        spec["our_team"] = spec["our_team"][:3]
        del spec["us"]["B"]
        del spec["them"]["B"]
        spec["field"] = {}
        built = snapshot_from_spec(spec, dex)
        with BattleHelperService(engine=engine, dex=dex) as service:
            assert service.team_index.size == 0
            assert service.meta is None
            analysis = service.analyze(built.snapshot, own_sets=built.own_sets)
            assert analysis.engine_version.endswith("@" + REGULATION.singles_format)
            assert analysis.outgoing
            assert analysis.incoming
    finally:
        engine.close()
