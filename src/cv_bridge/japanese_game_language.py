"""Conservative Japanese visible-text grammar; exact public names only.

Fixtures cover common kanji/kana announcements. Champions' live wording still
needs recording validation. Unknown lines and nicknames retain their raw text.
"""
from __future__ import annotations

import re

from src.battle_helper.localization import canonical_name, reverse_names
from .direct_text import plain_text

_STATS = {"攻撃": "Attack", "こうげき": "Attack", "防御": "Defense", "ぼうぎょ": "Defense",
          "特攻": "Sp. Atk", "とくこう": "Sp. Atk", "特防": "Sp. Def", "とくぼう": "Sp. Def",
          "素早さ": "Speed", "すばやさ": "Speed", "命中率": "accuracy", "めいちゅうりつ": "accuracy",
          "回避率": "evasiveness", "かいひりつ": "evasiveness"}
_LABELS = {"どく": "Poisoned", "もうどく": "Badly Poisoned", "やけど": "Burned",
           "まひ": "Paralyzed", "ねむり": "Asleep", "こおり": "Frozen",
           "いれかえ": "Switch in", "入れ替え": "Switch in", "交代": "Switch in",
           "キャンセル": "Cancel", "もどる": "Back", "戻る": "Back",
           "物理": "Physical", "ぶつり": "Physical", "特殊": "Special", "とくしゅ": "Special",
           "変化": "Status", "へんか": "Status"}
_FIXED = {
    "効果はバツグンだ": "It's super effective!", "こうかはバツグンだ": "It's super effective!",
    "効果はいまひとつのようだ": "It's not very effective...", "こうかはいまひとつのようだ": "It's not very effective...",
    "急所に当たった": "A critical hit!", "きゅうしょにあたった": "A critical hit!",
    "しかしうまく決まらなかった": "But it failed!", "しかしうまくきまらなかった": "But it failed!",
    "雨が降り始めた": "It started to rain!", "あめがふりはじめた": "It started to rain!",
    "雨が降りだした": "It started to rain!", "あめがふりだした": "It started to rain!",
    "雨がやんだ": "The rain stopped.", "あめがやんだ": "The rain stopped.",
    "日差しが強くなった": "The sunlight turned harsh!", "ひざしがつよくなった": "The sunlight turned harsh!",
    "日差しが元に戻った": "The harsh sunlight faded.", "ひざしがもとにもどった": "The harsh sunlight faded.",
    "砂あらしが吹き始めた": "A sandstorm kicked up!", "すなあらしがふきはじめた": "A sandstorm kicked up!",
    "砂あらしがおさまった": "The sandstorm subsided.", "すなあらしがおさまった": "The sandstorm subsided.",
    "雪が降り始めた": "It started to snow!", "ゆきがふりはじめた": "It started to snow!",
    "雪が降りだした": "It started to snow!", "ゆきがふりだした": "It started to snow!",
    "雪がやんだ": "The snow stopped.", "ゆきがやんだ": "The snow stopped.",
    "足元に草が生い茂った": "Grass grew to cover the battlefield!", "あしもとにくさがおいしげった": "Grass grew to cover the battlefield!",
    "足元の草が消えた": "The grass disappeared from the battlefield.", "あしもとのくさがきえた": "The grass disappeared from the battlefield.",
    "足元に電気がかけめぐる": "An electric current ran across the battlefield!", "あしもとにでんきがかけめぐる": "An electric current ran across the battlefield!",
    "足元の電気が消えた": "The electricity disappeared from the battlefield.", "あしもとのでんきがきえた": "The electricity disappeared from the battlefield.",
    "足元に霧が立ちこめた": "Mist swirled around the battlefield!", "あしもとにきりがたちこめた": "Mist swirled around the battlefield!",
    "足元の霧が消えた": "The mist disappeared from the battlefield.", "あしもとのきりがきえた": "The mist disappeared from the battlefield.",
    "足元が不思議な感じになった": "The battlefield got weird!", "あしもとがふしぎなかんじになった": "The battlefield got weird!",
    "足元の不思議な感じが消えた": "The weirdness disappeared from the battlefield.", "あしもとのふしぎなかんじがきえた": "The weirdness disappeared from the battlefield.",
    "ゆがんだ空間が元に戻った": "The twisted dimensions returned to normal!", "ゆがんだくうかんがもとにもどった": "The twisted dimensions returned to normal!",
    "勝負に勝った": "You won the battle!", "しょうぶにかった": "You won the battle!",
    "勝負に負けた": "You lost the battle!", "しょうぶにまけた": "You lost the battle!",
    "対戦が終了した": "The battle has ended!", "対戦が終了しました": "The battle has ended!",
    "たいせんがしゅうりょうした": "The battle has ended!",
}
_ENDINGS = (
    (r"(.+?)は(?:倒れた|たおれた)", "fainted!"),
    (r"(.+?)は(?:身を守った|みをまもった)", "protected itself!"),
    (r"(.+?)は(?:毒|どく)を(?:浴びた|あびた)", "was poisoned!"),
    (r"(.+?)は(?:猛毒|もうどく)を(?:浴びた|あびた)", "was badly poisoned!"),
    (r"(.+?)はやけどを(?:負った|おった)", "was burned!"),
    (r"(.+?)はまひして(?:技|わざ)が(?:出にくく|でにくく)なった", "was paralyzed!"),
    (r"(.+?)は(?:眠って|ねむって)しまった", "fell asleep!"),
    (r"(.+?)は(?:目を覚ました|めをさました)", "woke up!"),
    (r"(.+?)は(?:凍って|こおって)しまった", "was frozen solid!"),
    (r"(.+?)の(?:氷|こおり)が(?:溶けた|とけた)", "thawed out!"),
    (r"(.+?)は(?:混乱|こんらん)した", "became confused!"),
    (r"(.+?)の(?:混乱|こんらん)が(?:解けた|とけた)", "snapped out of its confusion!"),
    (r"(.+?)は(?:空間|くうかん)をゆがめた", "twisted the dimensions!"),
    (r"(.+?)はひるんで(?:動けない|うごけない)", "flinched and couldn't move!"),
    (r"(.+?)は(?:体が|からだが)しびれて(?:動けない|うごけない)", "couldn't move because it's paralyzed!"),
    (r"(.+?)は(?:毒|どく)のダメージを(?:受けている|うけている)", "is hurt by its poisoning!"),
    (r"(.+?)はやけどのダメージを(?:受けている|うけている)", "is hurt by its burn!"),
)


def _name(raw: str, kind: str) -> str | None:
    name = canonical_name(raw, kind, "ja")
    return name if name != raw else None


def _subject(raw: str) -> str | None:
    opponent = raw.startswith(("相手の", "あいての"))
    if opponent:
        raw = re.sub(r"^(?:相手の|あいての)", "", raw)
    mega = re.fullmatch(r"メガ(.+?)([XYZＸＹＺ])?", raw)
    if mega and (base := _name(mega[1], "species")):
        suffix = mega[2].translate(str.maketrans("ＸＹＺ", "XYZ")) if mega[2] else ""
        name = f"Mega {base}{' ' + suffix if suffix else ''}"
    else:
        name = _name(raw, "species")
    return ("The opposing " if opponent else "") + name if name else None


def _species_list(raw: str) -> str | None:
    names = [_subject(part) for part in re.split(r"[、，,!！]|と", raw) if part]
    return " and ".join(names) if 1 <= len(names) <= 2 and all(names) else None


def canonical_japanese_text(text: str) -> str:
    cleaned = plain_text(text).strip()
    popup = re.fullmatch(r"(.+?)の\s*\n\s*(.+?)[！!。.]?", cleaned)
    if popup:
        owner = _subject(re.sub(r"\s+", "", popup[1]))
        raw_name = re.sub(r"\s+", "", popup[2]).rstrip("！!。.")
        names = {table[raw_name] for kind in ("abilities", "items")
                 if raw_name in (table := reverse_names(kind, "ja"))}
        if owner and len(names) == 1:
            return f"{owner}'s\n{next(iter(names))}"
    value = re.sub(r"\s+", "", cleaned).rstrip("！!。.…")
    if value in _FIXED:
        return _FIXED[value]
    if value in _LABELS:
        return _LABELS[value]
    for kind in ("species", "moves", "abilities", "items", "types"):
        if name := _name(value, kind):
            return name
    sent = re.fullmatch(r"(?:ゆけっ|いけっ|行け)[！!](.+)", value)
    if sent and (names := _species_list(sent[1])):
        return f"Go! {names}!"
    sent = re.fullmatch(r".+?は(.+?)を(?:繰り出した|くりだした)", value)
    if sent and (names := _species_list(sent[1])):
        return f"Trainer sent out {names}!"
    leave = re.fullmatch(r"(.+?)[！!、,]?(?:戻れ|もどれ|戻っておいで|もどっておいで)", value)
    if leave and (subject := _subject(leave[1])):
        return f"{subject}, come back!"
    leave = re.fullmatch(r".+?は(.+?)を(?:引っ込めた|ひっこめた)", value)
    if leave and (subject := _subject(leave[1])):
        return f"Trainer withdrew {subject}!"
    # Both ownership (相手の) and some move names (つきのひかり) contain の.
    # A separator is valid only when both complete names resolve exactly.
    for separator in re.finditer("の", value):
        subject = _subject(value[:separator.start()])
        name = _name(value[separator.end():], "moves")
        if subject and name:
            return f"{subject} used {name}!"
    stat = re.fullmatch(r"(.+?)の(" + "|".join(_STATS) + r")が(ぐーんと|ぐぐーんと|がくっと|がくーんと)?(上がった|あがった|下がった|さがった)", value)
    if stat and stat[2] in _STATS and (subject := _subject(stat[1])):
        rising = stat[4] in {"上がった", "あがった"}
        stage = {None: 1, "ぐーんと": 2, "がくっと": 2, "ぐぐーんと": 3, "がくーんと": 3}[stat[3]]
        degree = {1: "", 2: " sharply" if rising else " harshly", 3: " drastically" if rising else " severely"}[stage]
        return f"{subject}'s {_STATS[stat[2]]} {'rose' if rising else 'fell'}{degree}!"
    for pattern, ending in _ENDINGS:
        event = re.fullmatch(pattern, value)
        if event and (subject := _subject(event[1])):
            return f"{subject} {ending}"
    wind = re.fullmatch(r"(味方|みかた|相手|あいて)の(?:後ろ|うしろ)に(?:追い風|おいかぜ)が(?:吹いた|ふいた)", value)
    if wind:
        side = "your" if wind[1] in {"味方", "みかた"} else "the opposing"
        return f"Tailwind blew from behind {side} team!"
    wind = re.fullmatch(r"(味方|みかた|相手|あいて)の(?:追い風|おいかぜ)が(?:止んだ|やんだ)", value)
    if wind:
        side = "Your" if wind[1] in {"味方", "みかた"} else "The opposing"
        return f"{side} team's Tailwind petered out!"
    screen = re.fullmatch(r"(味方|みかた|相手|あいて)の(ひかりのかべ|リフレクター|オーロラベール)が(?:なくなった|消えた|きえた)", value)
    if screen:
        side = "Your" if screen[1] in {"味方", "みかた"} else "The opposing"
        return f"{side} team's {_name(screen[2], 'moves')} wore off!"
    screen = re.fullmatch(r"(味方|みかた|相手|あいて)(?:は|の)(ひかりのかべ|リフレクター|オーロラベール)で(?:物理|ぶつり|特殊|とくしゅ|物理と特殊|ぶつりととくしゅ)に(?:強く|つよく)なった", value)
    if screen:
        side = "your" if screen[1] in {"味方", "みかた"} else "the opposing"
        return f"{_name(screen[2], 'moves')} made {side} team stronger!"
    mega = re.fullmatch(r"(.+?)は(メガ.+?)にメガシンカした", value)
    if mega and (subject := _subject(mega[1])) and (form := _subject(mega[2])):
        return f"{subject} Mega Evolved into {form}!"
    # Questions and requests to surrender are not completed results.
    if re.fullmatch(r"[^？?]+との(?:勝負|しょうぶ)に(?:勝った|かった|負けた|まけた)", value):
        return "The battle has ended!"
    if re.fullmatch(r"[^？?]+は(?:降参|こうさん)した", value):
        return "The battle has ended!"
    return text
