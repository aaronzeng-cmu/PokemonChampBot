"""One language switch: names, visible evidence, replay and Qt display text."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from string import Formatter

import pytest

from src.battle_helper.localization import (LANGUAGES, canonical_name, localize_names, name_catalog,
                                             save_language, saved_language)
from src.cv_bridge.direct_battle_log import parse_direct_log_event
from src.cv_bridge.game_language import canonical_game_row, canonical_game_text


@pytest.mark.parametrize("chinese,english", [
    ("对手的烈咬陆鲨使出了地震！", "The opposing Garchomp used Earthquake!"),
    ("美纳斯使出了冰冻光束！", "Milotic used Ice Beam!"),
    ("对手的超级喷火龙X使出了守住！", "The opposing Mega Charizard X used Protect!"),
    ("小明派出了爱管侍和九尾！", "Trainer sent out Indeedee and Ninetales!"),
    ("小明派出了烈咬陆鲨！", "Trainer sent out Garchomp!"),
    ("去吧！美纳斯和炽焰咆哮虎！", "Go! Milotic and Incineroar!"),
    ("回来吧，美纳斯！", "Milotic, come back!"),
    ("小明收回了烈咬陆鲨！", "Trainer withdrew Garchomp!"),
    ("对手的爱管侍倒下了！", "The opposing Indeedee fainted!"),
    ("对手的炽焰咆哮虎的攻击大幅降低了！", "The opposing Incineroar's Attack fell harshly!"),
    ("烈咬陆鲨的速度提高了！", "Garchomp's Speed rose!"),
    ("美纳斯中毒了！", "Milotic was poisoned!"),
    ("美纳斯醒来了！", "Milotic woke up!"),
    ("对手的烈咬陆鲨保护了自己！", "The opposing Garchomp protected itself!"),
    ("下起了雪！", "It started to snow!"),
    ("下起了雨！", "It started to rain!"),
    ("雨停了！", "The rain stopped."),
    ("脚下变得奇怪了！", "The battlefield got weird!"),
    ("脚下恢复原状了！", "The weirdness disappeared from the battlefield."),
    ("爱管侍扭曲了空间！", "Indeedee twisted the dimensions!"),
    ("扭曲的空间恢复了！", "The twisted dimensions returned to normal!"),
    ("喷火龙超级进化成了超级喷火龙X！", "Charizard Mega Evolved into Mega Charizard X!"),
    ("对手的炽焰咆哮虎的\n威吓", "The opposing Incineroar's\nIntimidate"),
    ("美纳斯的\n文柚果", "Milotic's\nSitrus Berry"),
    ("你获胜了！", "You won the battle!"),
    ("你输了！", "You lost the battle!"),
    ("对战结束了！", "The battle has ended!"),
    ("我方周围刮起了顺风！", "Tailwind blew from behind your team!"),
    ("对手周围刮起了顺风！", "Tailwind blew from behind the opposing team!"),
    ("对手的顺风停止了！", "The opposing team's Tailwind petered out!"),
    ("我方的光墙消失了！", "Your team's Light Screen wore off!"),
    ("反射壁使对方的防御变强了！", "Reflect made the opposing team stronger!"),
])
def test_chinese_events_match_english(chinese, english):
    expected = parse_direct_log_event(english)
    assert expected is not None
    assert parse_direct_log_event(chinese, language="zh-Hans") == expected


@pytest.mark.parametrize("text", ["谜之宝可梦使出了地震！", "小明派出了小可爱！",
                                      "烈咬陆鲨使出了未知招式！", "是否要认输？",
                                      "你战胜了小明吗？"])
def test_unsupported_names_and_confirmation_are_not_battle_events(text):
    assert canonical_game_text(text, "zh-Hans") == text
    assert parse_direct_log_event(text, language="zh-Hans") is None


def test_language_gates_names_and_text():
    assert canonical_name("美纳斯", "species") == "美纳斯"
    assert canonical_name("美纳斯", "species", "zh-Hans") == "Milotic"
    assert canonical_name("九尾", "species", "zh-Hans") == "Ninetales"
    assert canonical_name("小可爱", "species", "zh-Hans") == "小可爱"
    assert parse_direct_log_event("对手的烈咬陆鲨使出了地震！") is None
    assert localize_names("Ninetales (Alola) · Ice Beam · Snow Warning", "zh-Hans") == "九尾 (阿罗拉) · 冰冻光束 · 降雪"
    assert localize_names("C:/teams/Milotic/team.txt", "zh-Hans") == "C:/teams/Milotic/team.txt"


def test_original_rows_and_numeric_evidence_survive_normalization():
    row = {"sequence": 7, "kind": "battle_ui_graph_candidate", "payload": {
        "payload_form": "observation", "state_authority": False,
        "moves": [{"name": "守住", "pp": 16}],
        "targets": [{"name": "美纳斯", "move_name": "冰冻光束"}],
        "native_pokemon": [{"identity": {"name": "烈咬陆鲨", "form": 0, "gender": 1},
                            "current": {"hp": 100, "ability_text": "粗糙皮肤"}}],
        "labels": {"Name": {"text": "美纳斯"}}, "raw_hex": "abc123"}}
    original = deepcopy(row)
    normalized = canonical_game_row(row, "zh-Hans")
    assert row == original
    assert normalized["sequence"] == 7
    payload = normalized["payload"]
    assert payload["moves"] == [{"name": "Protect", "pp": 16}]
    assert payload["targets"] == [{"name": "Milotic", "move_name": "Ice Beam"}]
    assert payload["native_pokemon"][0]["identity"] == {"name": "Garchomp", "form": 0, "gender": 1}
    assert payload["native_pokemon"][0]["current"] == {"hp": 100, "ability_text": "Rough Skin"}
    assert payload["state_authority"] is False
    assert canonical_game_row(row, "en") is row


def test_shared_preference_preserves_desktop_settings(tmp_path, monkeypatch):
    import config.helper_paths as paths
    monkeypatch.setattr(paths, "user_root", lambda: tmp_path)
    prefs = tmp_path / "desktop.json"
    assert saved_language() == "en"
    prefs.write_text(json.dumps({"metadata_offline": True, "adb": "C:/LD/adb.exe"}), encoding="utf-8")
    save_language("zh-Hans")
    assert saved_language() == "zh-Hans"
    assert json.loads(prefs.read_text()) == {"metadata_offline": True, "adb": "C:/LD/adb.exe", "language": "zh-Hans"}
    with pytest.raises(ValueError):
        save_language("xx")
    assert saved_language() == "zh-Hans"
    prefs.write_text('{"language": []}', encoding="utf-8")
    assert saved_language() == "en"


@pytest.mark.parametrize("language,intimidate", [("zh-Hans", "威吓"), ("zh-Hant", "威嚇")])
def test_catalog_is_offline_complete_and_versioned(language, intimidate):
    names = name_catalog(language)
    assert len(names["species"]) >= 1025
    assert len(names["moves"]) >= 900
    assert len(names["revision"]) == 40
    assert names["language"] == language
    assert names["abilities"]["Intimidate"] == intimidate
    assert names["items"]["Sitrus Berry"] == "文柚果"


def test_direct_source_chinese_pair_slots_and_end():
    from src.cv_bridge.direct_policy_source import DirectPolicySource
    source = DirectPolicySource(language="zh-Hans")
    for sequence, text in enumerate(("小明派出了烈咬陆鲨和爱管侍！",
                                     "对手的烈咬陆鲨使出了地震！", "对战结束了！"), 1):
        row = {"sequence": sequence, "host_monotonic_ns": sequence * 10**9,
               "kind": "ui_text_candidate", "payload": {"phase": "changed", "text": text}}
        source.consume_row(row)
        assert row["payload"]["text"] == text
        if sequence == 1:
            slots = source._opponent_field.export()
            assert slots["A"]["species"] == "garchomp"
            assert slots["B"]["species"] == "indeedee"
    assert source._display_frozen is True


def test_chinese_replay_has_canonical_packets_and_native_bookmark(tmp_path):
    from test_battle_helper_direct_ingress import _journal
    from src.battle_helper.dex import get_dex
    from src.battle_helper.direct_ingress import replay_direct_helper_source
    events = _journal(tmp_path, source_time_ns=10**9)
    with events.open("a", encoding="utf-8") as stream:
        for sequence, text in enumerate(("小明派出了烈咬陆鲨和爱管侍！", "对手的烈咬陆鲨使出了地震！"), 4):
            stream.write(json.dumps({"sequence": sequence, "host_monotonic_ns": 10**9 + sequence,
                                    "kind": "ui_text_candidate", "payload": {"phase": "changed", "text": text}}, ensure_ascii=False) + "\n")
    source = replay_direct_helper_source(events, get_dex(), language="zh-Hans")
    assert any("地震" in mark.label for mark in source.bookmarks)
    assert any(packet.get("text_opponent_slots", {}).get("A", {}).get("species") == "garchomp"
               for packet in source._packets)


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from src.battle_helper.ui.localization import install_localization
    app = QApplication.instance() or QApplication([])
    install_localization(app, "en")
    yield app
    install_localization(app, "en")


def test_display_switch_is_reversible_and_preserves_inputs_and_ids(qapp):
    from PySide6.QtWidgets import QComboBox, QLabel, QLineEdit, QTabWidget, QVBoxLayout, QWidget
    from src.battle_helper.ui.localization import install_localization, translate_tree
    window = QWidget()
    layout = QVBoxLayout(window)
    label, edit, combo, tabs = QLabel("Effective Speed"), QLineEdit("Milotic"), QComboBox(), QTabWidget()
    combo.addItem("Singles", "canonical-format-id")
    tabs.addTab(QWidget(), "Damage")
    for widget in (label, edit, combo, tabs):
        layout.addWidget(widget)
    install_localization(qapp, "zh-Hans")
    translate_tree(window)
    assert label.text() == "实际速度"
    assert combo.currentText() == "单打"
    assert combo.currentData() == "canonical-format-id"
    assert edit.text() == "Milotic"
    assert tabs.tabText(0) == "伤害"
    label.setText("Waiting for battle")
    translate_tree(window)
    assert label.text() == "等待对战"
    install_localization(qapp, "en")
    translate_tree(window)
    assert label.text() == "Waiting for battle"
    assert combo.currentText() == "Singles"
    assert tabs.tabText(0) == "Damage"
    window.close()


def test_translation_templates_preserve_placeholders(qapp):
    from src.battle_helper.ui.localization import catalog, install_localization, tr
    fields = lambda s: {f for _, f, _, _ in Formatter().parse(s) if f is not None}
    assert catalog("zh-Hans").keys() == catalog("zh-Hant").keys() == catalog("ja").keys()
    for language in ("zh-Hans", "zh-Hant", "ja"):
        for english, chinese in catalog(language).items():
            assert fields(english) == fields(chinese), (language, english)
    install_localization(qapp, "zh-Hans")
    assert tr("Assumptions (3)") == "假设（3）"
    assert tr("Turn 12") == "第 12 回合"
    assert tr("Your A · Milotic") == "我方 A · 美纳斯"
    assert tr("Trick Room · 4 turns") == "戏法空间 · 4 回合"
    assert tr("Field · Snow · 5 turns (board)") == "场地 · 雪天 · 5 回合（局面数据）"
    assert tr("Earlier within the same priority → Higher Speed · ties possible · Ranges show possibilities; * marks assumptions") == "相同优先度下速度越高越先行动 · 可能同速 · 范围表示可能值；* 表示假设"


def test_chinese_log_export_redacts_trainer_and_keeps_canonical_machine_text(tmp_path):
    import gzip
    from test_battle_helper_hosted import session
    from src.battle_helper.log_sharing import export_session
    path = session(tmp_path / "session")
    events = path / "events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    rows[2]["payload"]["text"] = "秘密玩家派出了皮卡丘！"
    rows.insert(-1, {"kind": "ui_text_candidate", "payload": {
        "phase": "changed", "text": "对手的皮卡丘使出了十万伏特！"}})
    events.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    exported = json.loads(gzip.decompress(export_session(path)))
    assert exported["messages"] == [
        {"human": "[player]派出了皮卡丘！", "machine": "|switch|p2|Pikachu"},
        {"human": "对手的皮卡丘使出了十万伏特！", "machine": "|move|p2:Pikachu|thunderbolt"},
    ]


@pytest.mark.parametrize("profile_name", ["lean", "standard"])
def test_menu_switch_persists_for_both_profiles_and_updates_controller(qapp, tmp_path, monkeypatch, profile_name):
    import config.helper_paths as paths
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.main_window import CompanionWindow
    from src.battle_helper.ui.desktop_services import DesktopServices
    from src.battle_helper.runtime import LEAN_PROFILE, STANDARD_PROFILE
    monkeypatch.setattr(paths, "user_root", lambda: tmp_path)
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    services = DesktopServices(window, LEAN_PROFILE if profile_name == "lean" else STANDARD_PROFILE)
    window.desktop_services = services
    services.change_language("zh-Hans")
    assert controller.language == "zh-Hans"
    assert saved_language() == "zh-Hans"
    assert window._tabs_widget.tabText(0) == "伤害"
    assert next(a for a in services.language_group.actions() if a.isChecked()).data() == "zh-Hans"
    from src.battle_helper.localization import LANGUAGES
    assert {a.data(): a.text() for a in services.language_group.actions()} == LANGUAGES
    traditional = next(a for a in services.language_group.actions() if a.data() == "zh-Hant")
    traditional.trigger()
    assert controller.language == saved_language() == "zh-Hant"
    assert window._tabs_widget.tabText(0) == "傷害"
    assert traditional.isChecked()
    japanese = next(a for a in services.language_group.actions() if a.data() == "ja")
    japanese.trigger()
    assert controller.language == saved_language() == "ja"
    assert window._tabs_widget.tabText(0) == "ダメージ"
    assert japanese.isChecked()
    services.change_language("zh-Hans")
    assert window._tabs_widget.tabText(0) == "伤害"
    services.change_language("en")
    assert controller.language == "en"
    assert window._tabs_widget.tabText(0) == "Damage"
    assert saved_language() == "en"
    window.close()


@pytest.mark.parametrize("language,text", [
    ("zh-Hans", "小明派出了烈咬陆鲨和爱管侍！"),
    ("zh-Hant", "小明派出了烈咬陸鯊和愛管侍！"),
    ("ja", "トレーナーはガブリアスとイエッサンをくりだした！"),
])
def test_switch_rebuilds_replay_as_new_generation(qapp, tmp_path, language, text):
    from test_battle_helper_direct_ingress import _journal
    from src.battle_helper.ui.controller import HelperController
    events = _journal(tmp_path, source_time_ns=10**9)
    with events.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"sequence": 4, "host_monotonic_ns": 10**9 + 4,
                                "kind": "ui_text_candidate", "payload": {
                                    "phase": "changed", "text": text}}, ensure_ascii=False) + "\n")
    controller = HelperController(start_worker=False)
    controller.open_direct_journal(events)
    previous_generation = controller.gate.source_generation
    controller.set_language(language)
    assert controller.gate.source_generation > previous_generation
    assert any(packet.get("text_opponent_slots", {}).get("A", {}).get("species") == "garchomp"
               for packet in controller.source._packets)
    controller.close()


@pytest.mark.parametrize("language", [language for language in LANGUAGES if language != "en"])
def test_live_switch_replaces_follower_without_stopping_recording(qapp, tmp_path, monkeypatch, language):
    from test_battle_helper_direct_ingress import _journal
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource
    from src.battle_helper.ui.controller import HelperController
    # Exercise the owned follower boundary without attaching to any emulator.
    monkeypatch.setattr(DirectFollowSnapshotSource, "_follow_loop", lambda self: None)
    events = _journal(tmp_path, source_time_ns=10**9)
    original = events.read_bytes()
    controller = HelperController(start_worker=False)
    controller.open_direct_follow(events)
    previous = controller.source
    generation = controller.gate.source_generation
    controller.set_language(language)
    assert controller.source is not previous
    assert previous._stop.is_set()
    assert controller.source._source.language == language
    assert controller.source_kind == "live"
    assert controller.gate.source_generation > generation
    assert events.read_bytes() == original
    controller.close()


def test_failed_language_save_keeps_ui_and_controller(qapp, tmp_path, monkeypatch):
    import src.battle_helper.localization as localization
    import config.helper_paths as paths
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.main_window import CompanionWindow
    from src.battle_helper.ui.desktop_services import DesktopServices, QMessageBox
    from src.battle_helper.runtime import STANDARD_PROFILE
    monkeypatch.setattr(paths, "user_root", lambda: tmp_path)
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    services = DesktopServices(window, STANDARD_PROFILE)
    window.desktop_services = services
    def fail(language):
        raise OSError("disk unavailable")
    monkeypatch.setattr(localization, "save_language", fail)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    services.change_language("zh-Hans")
    assert controller.language == "en"
    assert window._tabs_widget.tabText(0) == "Damage"
    assert next(a for a in services.language_group.actions() if a.isChecked()).data() == "en"
    window.close()
