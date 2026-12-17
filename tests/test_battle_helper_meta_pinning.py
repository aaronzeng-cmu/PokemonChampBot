"""Live priors change at new battle boundaries, not ordinary UI churn."""

from types import SimpleNamespace

from config.regulation import REGULATION
from src.battle_helper.contracts import BattleSnapshot
from src.battle_helper.ui.requests import AnalysisRequest
from src.battle_helper.ui.worker import AnalysisWorker


class Service:
    def __init__(self, format_id):
        self.dex = SimpleNamespace(format_id=format_id)
        self.battle_data = None
        self.installs = []
    def set_battle_data(self, provider):
        self.installs.append(provider)
        self.battle_data = provider


def request(battle_id="battle-one", source_generation=1, kind="live", fmt=None, stage="battle"):
    return AnalysisRequest(
        revision=1, source_generation=source_generation, source_kind=kind,
        snapshot=BattleSnapshot(session_id="session", battle_id=battle_id,
                                lifecycle_epoch=2, format_id=fmt or REGULATION.singles_format,
                                match_stage=stage),
    )


def test_same_battle_reconnect_cannot_repin_new_cache(monkeypatch):
    versions = [object(), object(), object()]
    calls = []
    def loader(*args, **kwargs):
        calls.append(kwargs["battle_format"])
        return versions[len(calls) - 1]
    monkeypatch.setattr("src.battle_helper.providers.champions_battle_data.load_champions_battle_data", loader)
    worker = AnalysisWorker(format_id=REGULATION.singles_format)
    worker._service = Service(REGULATION.singles_format)
    worker._pin_battle_data(request())
    assert worker._service.battle_data is versions[0]
    worker._pin_battle_data(request(source_generation=99))
    worker._pin_battle_data(request(stage="preview"))
    assert len(calls) == 1
    worker._pin_battle_data(request(battle_id="battle-two"))
    assert worker._service.battle_data is versions[1]
    assert calls == ["Singles", "Singles"]
    worker._pin_battle_data(request(battle_id="battle-three", fmt=REGULATION.doubles_format))
    assert calls[-1] == "Doubles"


def test_replay_override_and_no_meta_do_not_repin(monkeypatch):
    calls = []
    monkeypatch.setattr("src.battle_helper.providers.champions_battle_data.load_champions_battle_data",
                        lambda *a, **kw: calls.append(1))
    worker = AnalysisWorker(format_id=REGULATION.singles_format)
    worker._service = Service(REGULATION.singles_format)
    worker._pin_battle_data(request(kind="replay"))
    worker._pin_battle_data(request(stage="waiting"))
    override = AnalysisWorker(format_id=REGULATION.singles_format, battle_data_path="explicit.json")
    override._service = Service(REGULATION.singles_format)
    override._pin_battle_data(request())
    disabled = AnalysisWorker(format_id=REGULATION.singles_format,
                              helper_config=SimpleNamespace(include_meta_fallback=False))
    disabled._service = Service(REGULATION.singles_format)
    disabled._pin_battle_data(request())
    assert calls == []


def test_worker_initializes_offline_even_with_hosted_url(tmp_path, monkeypatch):
    from src.battle_helper.hosted import HostedServices
    from src.battle_helper.service import HelperConfig
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "https://unused.example")
    monkeypatch.setattr(HostedServices, "refresh_meta",
                        lambda self: (_ for _ in ()).throw(AssertionError("hosted metadata request")))
    worker = AnalysisWorker(helper_config=HelperConfig(include_public_teams=False))
    ready, failed = [], []
    worker.ready.connect(lambda: ready.append(True))
    worker.failed.connect(failed.append)
    worker.initialize()
    try:
        assert ready and not failed
        assert worker._service.battle_data is None
    finally:
        worker.shutdown()
