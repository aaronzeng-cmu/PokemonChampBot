"""Japanese names, conservative visible-text grammar and shared-language UI."""
from copy import deepcopy
import gzip
import json

import pytest

from test_battle_helper_localization import qapp
from src.battle_helper.localization import canonical_name, localize_names, name_catalog, reverse_names
from src.cv_bridge.direct_battle_log import parse_direct_log_event
from src.cv_bridge.game_language import canonical_game_row, canonical_game_text


@pytest.mark.parametrize("japanese,english", [
    ("相手の ガブリアスの じしん！", "The opposing Garchomp used Earthquake!"),
    ("あいての\nガブリアスの\nじしん！", "The opposing Garchomp used Earthquake!"),
    ("ミロカロスの れいとうビーム！", "Milotic used Ice Beam!"),
    ("相手のメガリザードンＸのまもる！", "The opposing Mega Charizard X used Protect!"),
    ("相手のドドゲザンのドゲザン！", "The opposing Kingambit used Kowtow Cleave!"),
    ("キュウコンのフリーズドライ！", "Ninetales used Freeze-Dry!"),
    ("ピカチュウの１０まんボルト！", "Pikachu used Thunderbolt!"),
    ("クレセリアのつきのひかり！", "Cresselia used Moonlight!"),
    ("相手のクレセリアのつきのひかり！", "The opposing Cresselia used Moonlight!"),
    ("秘密のトレーナーはイエッサンとキュウコンをくりだした！", "Trainer sent out Indeedee and Ninetales!"),
    ("トレーナーはガブリアスを繰り出した！", "Trainer sent out Garchomp!"),
    ("ゆけっ！ミロカロス！ガオガエン！", "Go! Milotic and Incineroar!"),
    ("ゆけっ！ミロカロスとガオガエン！", "Go! Milotic and Incineroar!"),
    ("ミロカロス！戻れ！", "Milotic, come back!"),
    ("ミロカロスもどっておいで！", "Milotic, come back!"),
    ("トレーナーはガブリアスを引っ込めた！", "Trainer withdrew Garchomp!"),
    ("トレーナーはガブリアスをひっこめた！", "Trainer withdrew Garchomp!"),
    ("相手のイエッサンは倒れた！", "The opposing Indeedee fainted!"),
    ("あいてのイエッサンはたおれた！", "The opposing Indeedee fainted!"),
    ("相手のガオガエンの攻撃ががくっと下がった！", "The opposing Incineroar's Attack fell harshly!"),
    ("ガブリアスの素早さが上がった！", "Garchomp's Speed rose!"),
    ("ガブリアスのぼうぎょがぐぐーんとあがった！", "Garchomp's Defense rose drastically!"),
    ("ミロカロスは毒を浴びた！", "Milotic was poisoned!"),
    ("ミロカロスはもうどくをあびた！", "Milotic was badly poisoned!"),
    ("ミロカロスはやけどを負った！", "Milotic was burned!"),
    ("ミロカロスはまひしてわざがでにくくなった！", "Milotic was paralyzed!"),
    ("ミロカロスは眠ってしまった！", "Milotic fell asleep!"),
    ("ミロカロスは目を覚ました！", "Milotic woke up!"),
    ("ミロカロスは凍ってしまった！", "Milotic was frozen solid!"),
    ("ミロカロスの氷が溶けた！", "Milotic thawed out!"),
    ("ミロカロスは混乱した！", "Milotic became confused!"),
    ("ミロカロスの混乱が解けた！", "Milotic snapped out of its confusion!"),
    ("相手のガブリアスは身を守った！", "The opposing Garchomp protected itself!"),
    ("ミロカロスはひるんで動けない！", "Milotic flinched and couldn't move!"),
    ("ミロカロスはからだがしびれてうごけない！", "Milotic couldn't move because it's paralyzed!"),
    ("ミロカロスは毒のダメージを受けている！", "Milotic is hurt by its poisoning!"),
    ("ミロカロスはやけどのダメージを受けている！", "Milotic is hurt by its burn!"),
    ("雪が降り始めた！", "It started to snow!"),
    ("ゆきがふりはじめた！", "It started to snow!"),
    ("雨が降りだした！", "It started to rain!"),
    ("あめがやんだ！", "The rain stopped."),
    ("日差しが強くなった！", "The sunlight turned harsh!"),
    ("砂あらしがおさまった！", "The sandstorm subsided."),
    ("足元が不思議な感じになった！", "The battlefield got weird!"),
    ("あしもとのふしぎなかんじがきえた！", "The weirdness disappeared from the battlefield."),
    ("イエッサンは空間をゆがめた！", "Indeedee twisted the dimensions!"),
    ("ゆがんだ空間が元に戻った！", "The twisted dimensions returned to normal!"),
    ("リザードンはメガリザードンXにメガシンカした！", "Charizard Mega Evolved into Mega Charizard X!"),
    ("相手のガオガエンの\nいかく", "The opposing Incineroar's\nIntimidate"),
    ("ミロカロスの\nオボンのみ", "Milotic's\nSitrus Berry"),
    ("イエッサンの\nサイコメイカー", "Indeedee's\nPsychic Surge"),
    ("勝負に勝った！", "You won the battle!"),
    ("勝負に負けた！", "You lost the battle!"),
    ("対戦が終了しました！", "The battle has ended!"),
    ("トレーナーは降参した！", "The battle has ended!"),
    ("トレーナーとの勝負に勝った！", "The battle has ended!"),
    ("味方の後ろに追い風が吹いた！", "Tailwind blew from behind your team!"),
    ("あいてのうしろにおいかぜがふいた！", "Tailwind blew from behind the opposing team!"),
    ("相手の追い風が止んだ！", "The opposing team's Tailwind petered out!"),
    ("味方のひかりのかべがなくなった！", "Your team's Light Screen wore off!"),
    ("相手のオーロラベールが消えた！", "The opposing team's Aurora Veil wore off!"),
    ("味方のひかりのかべで特殊に強くなった！", "Light Screen made your team stronger!"),
    ("効果はバツグンだ！", "It's super effective!"),
    ("きゅうしょにあたった！", "A critical hit!"),
])
def test_japanese_events_match_canonical_english(japanese, english):
    expected = parse_direct_log_event(english)
    assert expected is not None
    assert parse_direct_log_event(japanese, language="ja") == expected


@pytest.mark.parametrize("text", [
    "ガブちゃんのじしん！", "相手のピカの１０まんボルト！", "ミロカロスの知らない技！",
    "ポリゴン2のまもる！", "ピカチュウの10まんボルト！", "イエッサン♀のまもる！",
    "降参しますか？", "トレーナーとの勝負に勝った？", "トレーナーは降参した？",
    "ガブリアスの\n知らない特性", "ゆけっ！ミロカロス！ガオガエン！キュウコン！",
    "ミロカロスの体力が回復した！",
])
def test_unknown_nicknames_spellings_and_confirmation_stay_unresolved(text):
    assert canonical_game_text(text, "ja") == text
    assert parse_direct_log_event(text, language="ja") is None


@pytest.mark.parametrize("kind,english,japanese", [
    ("species", "Garchomp", "ガブリアス"), ("species", "Indeedee", "イエッサン"),
    ("species", "Kingambit", "ドドゲザン"), ("species", "Porygon2", "ポリゴン２"),
    ("moves", "Kowtow Cleave", "ドゲザン"), ("moves", "Thunderbolt", "１０まんボルト"),
    ("moves", "Dire Claw", "フェイタルクロー"), ("abilities", "Intimidate", "いかく"),
    ("items", "Clear Amulet", "クリアチャーム"), ("types", "Fighting", "かくとう"),
])
def test_exact_japanese_names_are_language_specific(kind, english, japanese):
    assert canonical_name(japanese, kind, "ja") == english
    assert canonical_name(japanese, kind, "en") == japanese
    assert canonical_name(japanese, kind, "zh-Hans") == japanese
    assert localize_names(english, "ja") == japanese


def test_japanese_catalog_and_official_kana_aliases_are_offline_and_pinned():
    names = name_catalog("ja")
    assert names["revision"] == name_catalog("zh-Hant")["revision"]
    assert names["sha256"] == name_catalog("zh-Hans")["sha256"]
    assert len(names["species"]) >= 1025 and len(names["moves"]) >= 900
    assert len(names["abilities"]) >= 310 and len(names["items"]) >= 2100
    assert canonical_name("ケッサクのちゃわん", "items", "ja") == "Masterpiece Teacup"
    # Round trips only for unambiguous exact names, including kana aliases.
    for kind in ("species", "moves", "abilities", "items", "types"):
        for japanese, english in reverse_names(kind, "ja").items():
            assert japanese in {names[kind][english], *names["aliases"][kind].get(english, [])}


def test_japanese_compact_observations_preserve_ids_and_raw_row():
    row = {"sequence": 7, "kind": "battle_ui_graph_candidate", "payload": {
        "payload_form": "observation", "state_authority": False,
        "moves": [{"name": "ドゲザン", "pp": 16}],
        "native_pokemon": [{"identity": {"name": "イエッサン", "form": 1, "gender": 1},
                            "current": {"hp": 100, "ability_text": "サイコメイカー"}}],
        "labels": {"Category": {"text": "変化"}}, "raw_hex": "abc123"}}
    original = deepcopy(row)
    expected = deepcopy(row)
    expected["payload"]["moves"][0]["name"] = "Kowtow Cleave"
    expected["payload"]["native_pokemon"][0]["identity"]["name"] = "Indeedee"
    expected["payload"]["native_pokemon"][0]["current"]["ability_text"] = "Psychic Surge"
    expected["payload"]["labels"]["Category"]["text"] = "Status"
    assert canonical_game_row(row, "ja") == expected
    assert row == original


def test_japanese_journal_slots_bookmarks_and_end(tmp_path):
    from test_battle_helper_direct_ingress import _journal
    from src.battle_helper.dex import get_dex
    from src.battle_helper.direct_ingress import replay_direct_helper_source
    events = _journal(tmp_path, source_time_ns=10**9)
    with events.open("a", encoding="utf-8") as stream:
        for sequence, text in enumerate(("トレーナーはガブリアスとイエッサンをくりだした！",
                                         "相手のガブリアスのじしん！", "対戦が終了しました！"), 4):
            stream.write(json.dumps({"sequence": sequence, "host_monotonic_ns": 10**9 + sequence,
                                    "kind": "ui_text_candidate", "payload": {"phase": "changed", "text": text}}, ensure_ascii=False) + "\n")
    source = replay_direct_helper_source(events, get_dex(), language="ja")
    assert any("じしん" in mark.label for mark in source.bookmarks)
    assert any(packet.get("text_opponent_slots", {}).get("A", {}).get("species") == "garchomp"
               and packet.get("text_opponent_slots", {}).get("B", {}).get("species") == "indeedee"
               for packet in source._packets)
    assert source._packets[-1]["match_stage"] == "ended"


def test_display_switch_restores_all_languages_and_preserves_inputs(qapp):
    from PySide6.QtWidgets import QComboBox, QLabel, QLineEdit, QVBoxLayout, QWidget
    from src.battle_helper.ui.localization import install_localization, translate_tree, tr
    window = QWidget()
    layout = QVBoxLayout(window)
    label = QLabel("Your A · Mimikyu · Freeze-Dry · Light Screen")
    edit, combo = QLineEdit("Milotic"), QComboBox()
    combo.addItem("Singles", "canonical-format-id")
    for widget in (label, edit, combo):
        layout.addWidget(widget)
    for language, expected, format_label in (
        ("ja", "自分 A · ミミッキュ · フリーズドライ · ひかりのかべ", "シングル"),
        ("zh-Hans", "我方 A · 谜拟丘 · 冷冻干燥 · 光墙", "单打"),
        ("zh-Hant", "我方 A · 謎擬Ｑ · 冷凍乾燥 · 光牆", "單打"),
        ("ja", "自分 A · ミミッキュ · フリーズドライ · ひかりのかべ", "シングル"),
        ("en", "Your A · Mimikyu · Freeze-Dry · Light Screen", "Singles"),
    ):
        install_localization(qapp, language)
        translate_tree(window)
        assert label.text() == expected
        assert combo.currentText() == format_label
        assert combo.currentData() == "canonical-format-id"
        assert edit.text() == "Milotic"
    install_localization(qapp, "ja")
    assert tr("Field · Snow · 5 turns (board)") == "フィールド · 雪 · 5 ターン（状況データ）"
    assert tr("Assumptions (3)") == "仮定（3）"
    assert tr("Trick Room · 4 turns") == "トリックルーム · 4 ターン"
    assert tr("C:/teams/Milotic/team.txt") == "C:/teams/Milotic/team.txt"
    window.close()


def test_japanese_export_redacts_trainer_without_touching_original(tmp_path):
    from test_battle_helper_hosted import session
    from src.battle_helper.log_sharing import export_session
    path = session(tmp_path / "session")
    events = path / "events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    rows[2]["payload"]["text"] = "秘密のトレーナーは イエッサンと キュウコンを くりだした！"
    for text in ("相手のガブリアスのじしん！", "秘密のトレーナーは ガブリアスを 引っ込めた！",
                 "秘密のトレーナーとの 勝負に 勝った！"):
        rows.insert(-1, {"kind": "ui_text_candidate", "payload": {"phase": "changed", "text": text}})
    events.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    original = events.read_bytes()
    exported = json.loads(gzip.decompress(export_session(path)))
    assert exported["messages"][0] == {
        "human": "[player]は イエッサンと キュウコンを くりだした！", "machine": "|switch|p2|Indeedee & Ninetales"}
    assert exported["messages"][1] == {"human": "相手のガブリアスのじしん！", "machine": "|move|p2:Garchomp|earthquake"}
    assert exported["messages"][2]["human"] == "[player]は ガブリアスを 引っ込めた！"
    assert exported["messages"][3]["human"] == "[player]との 勝負に 勝った！"
    assert "秘密のトレーナー" not in json.dumps(exported, ensure_ascii=False)
    assert events.read_bytes() == original
