"""Traditional vocabulary must be sourced separately from script conversion."""
from copy import deepcopy
import gzip
import json

import pytest

from test_battle_helper_localization import qapp
from src.battle_helper.localization import canonical_name, localize_names, name_catalog
from src.cv_bridge.direct_battle_log import parse_direct_log_event
from src.cv_bridge.game_language import canonical_game_row, canonical_game_text


@pytest.mark.parametrize("traditional,english", [
    ("對手的烈咬陸鯊使出了地震！", "The opposing Garchomp used Earthquake!"),
    ("美納斯使出了冰凍光束！", "Milotic used Ice Beam!"),
    ("對手的超級噴火龍X使出了守住！", "The opposing Mega Charizard X used Protect!"),
    ("小明派出了愛管侍和九尾！", "Trainer sent out Indeedee and Ninetales!"),
    ("小明派出了死神棺與謎擬Ｑ！", "Trainer sent out Cofagrigus and Mimikyu!"),
    ("去吧！流氓熊貓和炭小侍！", "Go! Pangoro and Charcadet!"),
    ("回來吧，美納斯！", "Milotic, come back!"),
    ("小明收回了烈咬陸鯊！", "Trainer withdrew Garchomp!"),
    ("對手的愛管侍倒下了！", "The opposing Indeedee fainted!"),
    ("對手的熾焰咆哮虎的攻擊大幅降低了！", "The opposing Incineroar's Attack fell harshly!"),
    ("烈咬陸鯊的防禦急劇上升了！", "Garchomp's Defense rose drastically!"),
    ("美納斯中毒了！", "Milotic was poisoned!"),
    ("美納斯醒來了！", "Milotic woke up!"),
    ("美納斯因麻痺而無法行動！", "Milotic couldn't move because it's paralyzed!"),
    ("對手的烈咬陸鯊保護了自己！", "The opposing Garchomp protected itself!"),
    ("下起了雪！", "It started to snow!"),
    ("下起了雨！", "It started to rain!"),
    ("雨停了！", "The rain stopped."),
    ("腳下變得奇怪了！", "The battlefield got weird!"),
    ("腳下恢復原狀了！", "The weirdness disappeared from the battlefield."),
    ("愛管侍扭曲了空間！", "Indeedee twisted the dimensions!"),
    ("扭曲的空間恢復了！", "The twisted dimensions returned to normal!"),
    ("噴火龍超級進化成了超級噴火龍X！", "Charizard Mega Evolved into Mega Charizard X!"),
    ("對手的熾焰咆哮虎的\n威嚇", "The opposing Incineroar's\nIntimidate"),
    ("美納斯的\n文柚果", "Milotic's\nSitrus Berry"),
    ("愛管侍的\n精神製造者", "Indeedee's\nPsychic Surge"),
    ("謎擬Ｑ的\n清淨墜飾", "Mimikyu's\nClear Amulet"),
    ("你獲勝了！", "You won the battle!"),
    ("你輸了！", "You lost the battle!"),
    ("對戰結束了！", "The battle has ended!"),
    ("小明認輸了！", "The battle has ended!"),
    ("我方周圍刮起了順風！", "Tailwind blew from behind your team!"),
    ("對手周圍刮起了順風！", "Tailwind blew from behind the opposing team!"),
    ("對手的順風停止了！", "The opposing team's Tailwind petered out!"),
    ("我方的光牆消失了！", "Your team's Light Screen wore off!"),
    ("反射壁使對方的防禦變強了！", "Reflect made the opposing team stronger!"),
    ("對手的仆刀將軍使出了仆斬！", "The opposing Kingambit used Kowtow Cleave!"),
    ("大狃拉使出了剋命爪！", "Sneasler used Dire Claw!"),
    ("九尾使出了冷凍乾燥！", "Ninetales used Freeze-Dry!"),
    ("熾焰咆哮虎使出了閃焰衝鋒！", "Incineroar used Flare Blitz!"),
])
def test_traditional_events_match_canonical_english(traditional, english):
    expected = parse_direct_log_event(english)
    assert expected is not None
    assert parse_direct_log_event(traditional, language="zh-Hant") == expected


@pytest.mark.parametrize("kind,english,simplified,traditional", [
    ("species", "Cofagrigus", "迭失棺", "死神棺"),
    ("species", "Pangoro", "霸道熊猫", "流氓熊貓"),
    ("species", "Mimikyu", "谜拟丘", "謎擬Ｑ"),
    ("species", "Porygon2", "多边兽２型", "多邊獸Ⅱ"),
    ("species", "Porygon-Z", "多边兽乙型", "多邊獸Ｚ"),
    ("species", "Ogerpon", "厄诡椪", "厄鬼椪"),
    ("species", "Flutter Mane", "振翼发", "振翼髮"),
    ("species", "Kingambit", "仆刀将军", "仆刀將軍"),
    ("moves", "Kowtow Cleave", "仆刀", "仆斬"),
    ("moves", "Dire Claw", "克命爪", "剋命爪"),
    ("moves", "Freeze-Dry", "冷冻干燥", "冷凍乾燥"),
    ("moves", "Light Screen", "光墙", "光牆"),
    ("abilities", "Psychic Surge", "精神制造者", "精神製造者"),
    ("abilities", "Stakeout", "蹲守", "監視"),
    ("items", "Clear Amulet", "清净坠饰", "清淨墜飾"),
    ("types", "Fighting", "格斗", "格鬥"),
])
def test_locale_names_are_exact_and_independent(kind, english, simplified, traditional):
    assert name_catalog("zh-Hans")[kind][english] == simplified
    assert name_catalog("zh-Hant")[kind][english] == traditional
    assert canonical_name(traditional, kind, "zh-Hant") == english
    assert canonical_name(simplified, kind, "zh-Hans") == english
    assert canonical_name(simplified, kind, "zh-Hant") == simplified
    assert canonical_name(traditional, kind, "zh-Hans") == traditional
    assert localize_names(english, "zh-Hant") == traditional
    assert localize_names(english, "zh-Hans") == simplified


@pytest.mark.parametrize("text", [
    "迭失棺使出了地震！", "謎擬丘使出了地震！", "振翼發使出了地震！",
    "仆刀將軍使出了仆刀！", "僕刀將軍使出了仆斬！", "大狃拉使出了克命爪！", "九尾使出了冷凍干燥！",
    "小明派出了小可愛！", "是否要認輸？", "你戰勝了小明嗎？",
])
def test_unofficial_conversions_and_questions_remain_unresolved(text):
    assert canonical_game_text(text, "zh-Hant") == text
    assert parse_direct_log_event(text, language="zh-Hant") is None


def test_traditional_compact_names_keep_identity_and_raw_evidence():
    row = {"sequence": 7, "kind": "battle_ui_graph_candidate", "payload": {
        "payload_form": "observation", "state_authority": False,
        "moves": [{"name": "仆斬", "pp": 16}],
        "native_pokemon": [{"identity": {"name": "謎擬Ｑ", "form": 0, "gender": 1},
                            "current": {"hp": 100, "item_text": "清淨墜飾"}}],
        "labels": {"Category": {"text": "變化"}}, "raw_hex": "abc123"}}
    original = deepcopy(row)
    normalized = canonical_game_row(row, "zh-Hant")
    expected = deepcopy(row)
    expected["payload"]["moves"][0]["name"] = "Kowtow Cleave"
    expected["payload"]["native_pokemon"][0]["identity"]["name"] = "Mimikyu"
    expected["payload"]["native_pokemon"][0]["current"]["item_text"] = "Clear Amulet"
    expected["payload"]["labels"]["Category"]["text"] = "Status"
    assert normalized == expected
    assert row == original


def test_traditional_replay_uses_names_and_retains_native_bookmarks(tmp_path):
    from test_battle_helper_direct_ingress import _journal
    from src.battle_helper.dex import get_dex
    from src.battle_helper.direct_ingress import replay_direct_helper_source
    events = _journal(tmp_path, source_time_ns=10**9)
    with events.open("a", encoding="utf-8") as stream:
        for sequence, text in enumerate(("小明派出了死神棺與謎擬Ｑ！", "對手的謎擬Ｑ使出了嬉鬧！", "對戰結束了！"), 4):
            stream.write(json.dumps({"sequence": sequence, "host_monotonic_ns": 10**9 + sequence,
                                    "kind": "ui_text_candidate", "payload": {"phase": "changed", "text": text}}, ensure_ascii=False) + "\n")
    source = replay_direct_helper_source(events, get_dex(), language="zh-Hant")
    assert any("嬉鬧" in mark.label for mark in source.bookmarks)
    assert any(packet.get("text_opponent_slots", {}).get("A", {}).get("species") == "cofagrigus"
               and packet.get("text_opponent_slots", {}).get("B", {}).get("species") == "mimikyu"
               for packet in source._packets)
    assert source._packets[-1]["match_stage"] == "ended"


def test_display_switch_uses_traditional_names_and_preserves_editable_content(qapp):
    from PySide6.QtWidgets import QComboBox, QLabel, QLineEdit, QVBoxLayout, QWidget
    from src.battle_helper.ui.localization import install_localization, translate_tree, tr
    window = QWidget()
    layout = QVBoxLayout(window)
    label = QLabel("Your A · Mimikyu · Freeze-Dry · Light Screen")
    edit, combo = QLineEdit("Cofagrigus"), QComboBox()
    combo.addItem("Cofagrigus", "cofagrigus")
    for widget in (label, edit, combo):
        layout.addWidget(widget)
    for language, expected, name in (
        ("zh-Hans", "我方 A · 谜拟丘 · 冷冻干燥 · 光墙", "迭失棺"),
        ("zh-Hant", "我方 A · 謎擬Ｑ · 冷凍乾燥 · 光牆", "死神棺"),
        ("zh-Hans", "我方 A · 谜拟丘 · 冷冻干燥 · 光墙", "迭失棺"),
        ("en", "Your A · Mimikyu · Freeze-Dry · Light Screen", "Cofagrigus"),
    ):
        install_localization(qapp, language)
        translate_tree(window)
        assert label.text() == expected
        assert combo.currentText() == name
        assert combo.currentData() == "cofagrigus"
        assert edit.text() == "Cofagrigus"
    install_localization(qapp, "zh-Hant")
    assert tr("Field · Snow · 5 turns (board)") == "場地 · 雪天 · 5 回合（局面資料）"
    assert tr("Assumptions (3)") == "假設（3）"
    assert tr("Trick Room · 4 turns") == "戲法空間 · 4 回合"
    assert tr("C:/teams/Mimikyu/team.txt") == "C:/teams/Mimikyu/team.txt"
    window.close()


def test_mixed_language_export_preserves_human_names_and_canonical_protocol(tmp_path):
    from test_battle_helper_hosted import session
    from src.battle_helper.log_sharing import export_session
    path = session(tmp_path / "session")
    events = path / "events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    rows[2]["payload"]["text"] = "秘密玩家派出了謎擬Ｑ！"
    for text in ("對手的仆刀將軍使出了仆斬！", "对手的皮卡丘使出了十万伏特！"):
        rows.insert(-1, {"kind": "ui_text_candidate", "payload": {"phase": "changed", "text": text}})
    events.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    exported = json.loads(gzip.decompress(export_session(path)))
    assert exported["messages"] == [
        {"human": "[player]派出了謎擬Ｑ！", "machine": "|switch|p2|Mimikyu"},
        {"human": "對手的仆刀將軍使出了仆斬！", "machine": "|move|p2:Kingambit|kowtowcleave"},
        {"human": "对手的皮卡丘使出了十万伏特！", "machine": "|move|p2:Pikachu|thunderbolt"},
    ]
