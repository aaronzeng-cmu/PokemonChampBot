"""Translate supported localized visible text at the helper boundary.

This deterministic grammar is deliberately conservative: unfamiliar lines and
nicknames stay unresolved. Original recorder rows are never modified. Localized
Champions wording still requires a live recording review; tests use fixtures.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import re

from src.battle_helper.localization import canonical_name, reverse_names, validate_language
from .direct_text import plain_text

_STAT_NAMES = {"攻击": "Attack", "防御": "Defense", "特攻": "Sp. Atk", "特防": "Sp. Def",
               "速度": "Speed", "命中率": "accuracy", "闪避率": "evasiveness"}
_LABELS = {"中毒": "Poisoned", "剧毒": "Badly Poisoned", "灼伤": "Burned", "麻痹": "Paralyzed",
           "睡眠": "Asleep", "冰冻": "Frozen", "替换": "Switch in", "换上场": "Switch in",
           "取消": "Cancel", "返回": "Back", "物理": "Physical", "特殊": "Special", "变化": "Status"}
_FIXED = {
    "效果绝佳": "It's super effective!", "效果绝佳了": "It's super effective!",
    "效果不好": "It's not very effective...", "击中了要害": "A critical hit!",
    "但是失败了": "But it failed!", "下起了雨": "It started to rain!",
    "雨停了": "The rain stopped.", "阳光变强了": "The sunlight turned harsh!",
    "日照变强了": "The sunlight turned harsh!", "阳光恢复原状了": "The harsh sunlight faded.",
    "刮起了沙暴": "A sandstorm kicked up!", "沙暴平息了": "The sandstorm subsided.",
    "下起了雪": "It started to snow!", "雪停了": "The snow stopped.",
    "脚下的草长出来了": "Grass grew to cover the battlefield!",
    "脚下的草消失了": "The grass disappeared from the battlefield.",
    "脚下的电流奔窜起来了": "An electric current ran across the battlefield!",
    "脚下的电流消失了": "The electricity disappeared from the battlefield.",
    "脚下弥漫起了雾气": "Mist swirled around the battlefield!",
    "脚下的雾气消失了": "The mist disappeared from the battlefield.",
    "脚下变得奇怪了": "The battlefield got weird!",
    "脚下恢复原状了": "The weirdness disappeared from the battlefield.",
    "扭曲的空间恢复了": "The twisted dimensions returned to normal!",
    "你获胜了": "You won the battle!", "你输了": "You lost the battle!",
    "对战结束了": "The battle has ended!",
}


# These substitutions apply ONLY to authored sentence/regex scaffolding, never
# to captured text or names. Traditional public names use their own exact table:
# e.g. Cofagrigus is 死神棺, Mimikyu is 謎擬Ｑ, Kowtow Cleave is 仆斬.
_HANT_GRAMMAR = str.maketrans({
    "与": "與", "为": "為", "乱": "亂", "伤": "傷", "体": "體", "冻": "凍",
    "击": "擊", "剧": "劇", "动": "動", "变": "變", "围": "圍", "场": "場",
    "墙": "牆", "复": "復", "对": "對", "弥": "彌", "强": "強", "战": "戰",
    "护": "護", "换": "換", "无": "無", "来": "來", "极": "極", "气": "氣",
    "状": "狀", "电": "電", "着": "著", "窜": "竄", "级": "級", "结": "結",
    "给": "給", "绝": "絕", "缩": "縮", "胜": "勝", "脚": "腳", "获": "獲",
    "认": "認", "败": "敗", "输": "輸", "进": "進", "长": "長", "闪": "閃",
    "间": "間", "阳": "陽", "雾": "霧", "顺": "順", "风": "風", "痹": "痺",
})


def _grammar(source: str, language: str) -> str:
    return source.translate(_HANT_GRAMMAR).replace("防御", "防禦") if language == "zh-Hant" else source


@lru_cache(maxsize=256)
def _pattern(source: str, language: str) -> re.Pattern:
    return re.compile(_grammar(source, language))


@lru_cache(maxsize=2)
def _vocabulary(language: str) -> tuple[dict, dict, dict]:
    return tuple({_grammar(key, language): value for key, value in mapping.items()}
                 for mapping in (_FIXED, _LABELS, _STAT_NAMES))


def _subject(raw: str, language: str) -> str | None:
    raw = raw.strip()
    opponent = False
    for prefix in (_grammar("对手的", language), _grammar("对方的", language)):
        if raw.startswith(prefix):
            opponent, raw = True, raw[len(prefix):]
            break
    mega = _pattern(r"(?:超级|Mega)(.+?)([XYZ])?", language).fullmatch(raw)
    if mega:
        base = canonical_name(mega[1], "species", language)
        if base != mega[1]:
            return ("The opposing " if opponent else "") + f"Mega {base}{' ' + mega[2] if mega[2] else ''}"
    name = canonical_name(raw, "species", language)
    # Do not convert a nickname or an incomplete species name into a dex ID.
    if name == raw and re.search(r"[\u3400-\u9fff]", raw):
        return None
    return ("The opposing " if opponent else "") + name


def _species_list(raw: str, language: str) -> str | None:
    values = _pattern(r"[、，,]|和|与", language).split(raw)
    subjects = [_subject(v, language) for v in values if v.strip()]
    return " and ".join(subjects) if 1 <= len(subjects) <= 2 and all(subjects) else None


def canonical_game_text(text: str, language: str = "en") -> str:
    validate_language(language)
    if language == "en":
        return text
    if language == "ja":
        from .japanese_game_language import canonical_japanese_text
        return canonical_japanese_text(text)
    if language not in {"zh-Hans", "zh-Hant"}:
        from .international_game_language import canonical_international_text
        return canonical_international_text(text, language)
    fixed, labels, stat_names = _vocabulary(language)
    def match(pattern: str, value: str):
        return _pattern(pattern, language).fullmatch(value)
    cleaned = plain_text(text).strip()
    # Popups retain their two-line structure for the existing ownership parser.
    popup = match(r"(.+?)的\s*\n\s*(.+?)[！!。.]?", cleaned)
    if popup:
        subject = _subject(popup[1], language)
        name = popup[2].rstrip("！!。.")
        known = [names[name] for kind in ("abilities", "items")
                 if name in (names := reverse_names(kind, language))]
        if subject and len(set(known)) == 1:
            return f"{subject}'s\n{known[0]}"
    value = re.sub(r"\s+", "", cleaned).rstrip("！!。.…")
    if value in fixed:
        return fixed[value]
    if value in labels:
        return labels[value]
    if match(r"你(?:战胜了|输给了)[^？?]+|[^？?]+认输了", value):
        return "The battle has ended!"
    wind = match(r"(我方|对手|对方)(?:的)?周围刮起了顺风", value)
    if wind:
        side = "your" if wind[1] == "我方" else "the opposing"
        return f"Tailwind blew from behind {side} team!"
    wind = match(r"(我方|对手|对方)的顺风(?:停止了|停息了)", value)
    if wind:
        side = "Your" if wind[1] == "我方" else "The opposing"
        return f"{side} team's Tailwind petered out!"
    screen = match(r"(我方|对手|对方)的(光墙|反射壁|极光幕)消失了", value)
    if screen:
        name = canonical_name(screen[2], "moves", language)
        side = "Your" if screen[1] == "我方" else "The opposing"
        return f"{side} team's {name} wore off!"
    screen = match(r"(光墙|反射壁|极光幕)使(我方|对手|对方)的(?:防御|特防|防御和特防)变强了", value)
    if screen:
        name = canonical_name(screen[1], "moves", language)
        side = "your" if screen[2] == "我方" else "the opposing"
        return f"{name} made {side} team stronger!"
    for kind in ("species", "moves", "abilities", "items", "types"):
        result = canonical_name(cleaned, kind, language)
        if result != cleaned:
            return result
    sent = match(r"(?:去吧|上吧)[！!，,](.+)", value)
    if sent and (names := _species_list(sent[1], language)):
        return f"Go! {names}!"
    sent = match(r"(.+?)(?:派出了|派出)(.+)", value)
    if sent and (names := _species_list(sent[2], language)):
        return f"Trainer sent out {names}!"
    leave = match(r"(?:回来吧|回来)[，,！!](.+)", value)
    if leave and (subject := _subject(leave[1], language)):
        return f"{subject}, come back!"
    leave = match(r".+?收回了(.+)", value)
    if leave and (subject := _subject(leave[1], language)):
        return f"Trainer withdrew {subject}!"
    move = match(r"(.+?)使出了(.+)", value)
    if move and (subject := _subject(move[1], language)):
        name = canonical_name(move[2], "moves", language)
        if name != move[2]:
            return f"{subject} used {name}!"
    stat = match(r"(.+?)的(攻击|防御|特攻|特防|速度|命中率|闪避率)(大幅|巨幅|急剧)?(提高|上升|降低|下降)了", value)
    if stat and (subject := _subject(stat[1], language)):
        rising = stat[4] in {"提高", "上升"}
        degree = {None: "", "大幅": " sharply" if rising else " harshly",
                  "巨幅": " drastically" if rising else " severely",
                  _grammar("急剧", language): " drastically" if rising else " severely"}[stat[3]]
        return f"{subject}'s {stat_names[stat[2]]} {'rose' if rising else 'fell'}{degree}!"
    for pattern, ending in (
        (r"(.+?)倒下了", "fainted!"), (r"(.+?)保护了自己", "protected itself!"),
        (r"(.+?)中毒了", "was poisoned!"), (r"(.+?)中了剧毒", "was badly poisoned!"),
        (r"(.+?)(?:灼伤了|被灼伤了)", "was burned!"),
        (r"(.+?)(?:麻痹了|被麻痹了)", "was paralyzed!"),
        (r"(.+?)(?:睡着了|陷入了睡眠)", "fell asleep!"), (r"(.+?)醒来了", "woke up!"),
        (r"(.+?)(?:被冻住了|被冰冻了)", "was frozen solid!"), (r"(.+?)的冰冻解除了", "thawed out!"),
        (r"(.+?)混乱了", "became confused!"), (r"(.+?)的混乱解除了", "snapped out of its confusion!"),
        (r"(.+?)扭曲了空间", "twisted the dimensions!"),
        (r"(.+?)因为畏缩而无法行动", "flinched and couldn't move!"),
        (r"(.+?)因麻痹而无法行动", "couldn't move because it's paralyzed!"),
        (r"(.+?)的体力回复了", "had its HP restored!"),
        (r"(.+?)因为中毒受到了伤害", "is hurt by poison!"),
        (r"(.+?)因为灼伤受到了伤害", "is hurt by its burn!"),
    ):
        event = match(pattern, value)
        if event and (subject := _subject(event[1], language)):
            return f"{subject} {ending}"
    # Explicit Mega text confirms evolution, but does not guess X/Y/Z forms.
    mega = match(r"(.+?)(?:超级进化|Mega进化)成了(.+)", value)
    if mega and (subject := _subject(mega[1], language)):
        form = mega[2]
        base = _subject(_pattern(r"^(?:超级|Mega)", language).sub("", form).rstrip("XYZ"), language)
        if base:
            suffix = form[-1] if form[-1:] in {"X", "Y", "Z"} else ""
            return f"{subject} Mega Evolved into Mega {base}{' ' + suffix if suffix else ''}!"
    return text


def canonical_game_row(row: Mapping, language: str) -> Mapping:
    """Copy rendered text leaves only; provenance and numeric facts are untouched."""
    validate_language(language)
    if language == "en":
        return row
    def convert(value, key=""):
        if isinstance(value, Mapping):
            return {k: convert(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [convert(v, key) for v in value]
        if isinstance(value, str) and key in {
            "text", "after_text", "name", "move_name", "ability_text", "item_text",
            "condition_text", "effectiveness_text", "holder_text", "revealed_name",
            "description", "species_name", "pokemon_name",
        }:
            return canonical_game_text(value, language)
        return value
    return convert(row)
