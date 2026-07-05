"""Translate English battle-log text (from OCR) into structured events.

The Champions HUD prints one human-readable line per protocol event during
animations, e.g. ``"Gyarados's Attack and Speed rose!"``. OCR of that line is
rarely perfect, so the rules here are deliberately lenient: case-insensitive,
punctuation-agnostic, tolerant of a dropped possessive apostrophe, and adverb
position is not assumed.

Events are emitted as plain dicts consumed by ``LiveBattleTracker.apply_log_event``.
Entity resolution (mapping a name -> active slot) happens in the tracker, which is
the only component that knows the current actives; the parser only flags whether
the subject is an opponent ("the opposing X" / "the foe's X").
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Sequence

from poke_env.data import to_id_str

# English stat name -> Showdown short key (matches log_tracker boosts dict).
_STAT_KEYS: dict[str, str] = {
    "attack": "atk",
    "defense": "def",
    "defence": "def",
    "special attack": "spa",
    "sp atk": "spa",
    "sp. atk": "spa",
    "sp attack": "spa",
    "sp. attack": "spa",
    "spatk": "spa",
    "special defense": "spd",
    "special defence": "spd",
    "sp def": "spd",
    "sp. def": "spd",
    "sp defense": "spd",
    "sp. defense": "spd",
    "spdef": "spd",
    "speed": "spe",
    "accuracy": "accuracy",
    "evasion": "evasion",
    "evasiveness": "evasion",
    "critical hit ratio": "crit",
    "critical-hit ratio": "crit",
}

# Adverb -> magnitude. Real Pokémon semantics: sharply=2, drastically=3
# (likewise harshly=2, severely=3 for drops). Adjust here if you prefer the
# simplified +2 for "drastically".
_MAGNITUDE_ADVERBS: dict[str, int] = {
    "drastically": 3,
    "severely": 3,
    "sharply": 2,
    "harshly": 2,
}

_OPPONENT_PREFIXES = (
    "the opposing ",
    "the foe's ",
    "the foe ",
    "opposing ",
    "foe's ",
)

# Weather phrase fragments -> Showdown weather id (matches state_tokenizer).
_WEATHER_RULES: list[tuple[str, str]] = [
    ("sunlight turned harsh", "sunnyday"),
    ("sunlight is strong", "sunnyday"),
    ("started to rain", "raindance"),
    ("began to rain", "raindance"),
    ("is raining", "raindance"),
    ("sandstorm kicked up", "sandstorm"),
    ("sandstorm is raging", "sandstorm"),
    ("started to snow", "snowscape"),
    ("began to snow", "snowscape"),
    ("snow started", "snowscape"),
    ("it is snowing", "snowscape"),
    ("started to hail", "hail"),
    ("is hailing", "hail"),
]

# Terrain phrase fragments -> terrain id fragment.
_TERRAIN_RULES: list[tuple[str, str]] = [
    ("electric terrain", "electricterrain"),
    ("grassy terrain", "grassyterrain"),
    ("misty terrain", "mistyterrain"),
    ("psychic terrain", "psychicterrain"),
]


# Stat words used to anchor the "Sp: Atk" -> "Sp. Atk" OCR fix.
_SP_STAT_WORD = r"(atk|atck|attack|def|defense|defence)"


def normalize_text(text: str) -> str:
    """Clean OCR artifacts before regex parsing (case preserved for names).

    - Normalize unicode apostrophes / backticks and collapse whitespace.
    - Fix the colon-for-period stat typo: ``"Sp: Atk" -> "Sp. Atk"``.
    - Force trailing OCR misreads of ``!`` (``1`` / ``I`` / a single stray ``l``)
      back into a real ``!`` so faint / stat / move rules fire. A *single* trailing
      ``l`` is stripped so double-``l`` verbs survive (``"felll" -> "fell!"``,
      not ``"fel!"``).
    """
    text = text.replace("\u2019", "'").replace("`", "'")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return text

    text = re.sub(
        rf"(?i)\bsp\s*[:.]\s*{_SP_STAT_WORD}\b",
        lambda m: "Sp. " + m.group(1),
        text,
    )

    text = re.sub(r"[1I!]+$", "!", text)
    if text.endswith("l"):
        text = text[:-1] + "!"
    return text


# Common OCR misreads of fixed battle-log phrases (applied before token fuzzy-match).
_PHRASE_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bthe opposic\b"), "The opposing"),
    (re.compile(r"(?i)\bthe opposin\b"), "The opposing"),
    (re.compile(r"(?i)\bthe opposi\b"), "The opposing"),
    (re.compile(r"(?i)\bthe oppos\b"), "The opposing"),
    (re.compile(r"(?i)\bopposic\b"), "opposing"),
    (re.compile(r"(?i)\bthe foe s\b"), "The foe's"),
    (re.compile(r"(?i)\bcant\b"), "can't"),
    # Only fix "Its" -> "It's" for effectiveness lines; leave "its burn/poisoning" alone.
    (re.compile(r"(?i)\bIts(?=\s+(?:super|not\s+very|mostly)\s+effective)"), "It's"),
    (re.compile(r"(?i)\bZe opposing\b"), "The opposing"),
    (re.compile(r"(?i)\binstantlyl\b"), "instantly"),
    (re.compile(r"(?i)\bIrcineroar\b"), "Incineroar"),
    (re.compile(r"(?i)\bECeruledge\b"), "Ceruledge"),
    (re.compile(r"(?i)\bGol Ninetales\b"), "Go! Ninetales"),
    # Digit-for-letter: "Kommo-0" from EasyOCR on the hyphenated name.
    (re.compile(r"(?i)\bKommo[- ]?0\b"), "Kommo-o"),
    (re.compile(r"(?i)\bshook off the tauntl\b"), "shook off the taunt"),
    (re.compile(r"(?i)\bFlash Firel\b"), "Flash Fire"),
    (re.compile(r"(?i)\bsentout\b"), "sent out"),
    (re.compile(r"(?i)\bpoisoningl\b"), "poisoning"),
    (re.compile(r"(?i)\bencorel\b"), "encore"),
    (re.compile(r"(?i)\bprotected itselfl\b"), "protected itself"),
    (re.compile(r"(?i)\bbut it failedl\b"), "But it failed"),
    (re.compile(r"(?i)\bsnow stoppedl\b"), "snow stopped"),
    # Mid-line triple-l on "fell" — use ``fell!`` so trailing-l normalization
    # does not turn end-of-string ``fell`` into ``fel!``.
    (re.compile(r"(?i)\bfelll\b"), "fell!"),
    (re.compile(r"(?i)\bpover\b"), "power"),
)

_MOVE_VOCAB: frozenset[str] | None = None
_SPECIES_VOCAB: frozenset[str] | None = None


def _load_move_vocab() -> frozenset[str]:
    global _MOVE_VOCAB
    if _MOVE_VOCAB is None:
        ids: set[str] = set()
        try:
            from poke_env.data import GenData

            for entry in GenData.from_gen(9).moves.values():
                name = entry.get("name") if isinstance(entry, dict) else None
                if name:
                    ids.add(to_id_str(name))
        except Exception:
            pass
        _MOVE_VOCAB = frozenset(ids)
    return _MOVE_VOCAB


def _load_species_vocab() -> frozenset[str]:
    global _SPECIES_VOCAB
    if _SPECIES_VOCAB is None:
        ids: set[str] = set()
        try:
            from poke_env.data import GenData

            for entry in GenData.from_gen(9).pokedex.values():
                name = entry.get("name") if isinstance(entry, dict) else None
                if name:
                    ids.add(to_id_str(name))
        except Exception:
            pass
        _SPECIES_VOCAB = frozenset(ids)
    return _SPECIES_VOCAB


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _fuzzy_vocab_id(
    raw: str,
    vocab: frozenset[str],
    *,
    cutoff: float = 0.72,
    extra: Sequence[str] | None = None,
) -> str | None:
    """Map a noisy OCR token/phrase to the nearest vocab id, or ``None``."""
    key = _norm_token(raw)
    if not key:
        return None
    pool = set(vocab)
    if extra:
        pool.update(to_id_str(x) for x in extra if x)
    # OCR often reads "o" as "0" (Kommo-o -> Kommo-0); try both forms.
    candidates = [key]
    if "0" in key:
        candidates.append(key.replace("0", "o"))
    for cand in candidates:
        if cand in pool:
            return cand
    # Substring: "pinmissilel" may embed the id. Require both sides to be long
    # enough so "It" does not latch "tyranitar" (contains "it").
    for cand in candidates:
        if len(cand) < 4:
            continue
        for vid in pool:
            if len(vid) >= 4 and (vid in cand or cand in vid):
                return vid
    for cand in candidates:
        match = difflib.get_close_matches(cand, sorted(pool), n=1, cutoff=cutoff)
        if match:
            return match[0]
    return None


def _display_name_for_id(species_id: str, raw_fallback: str) -> str:
    """Best-effort display name preserving OCR title case when possible."""
    if raw_fallback and _norm_token(raw_fallback) == _norm_token(species_id):
        return raw_fallback.strip()
    return species_id.replace("-", " ").title()


def _sanitize_trailing_ocr(text: str) -> str:
    """Strip predictable trailing OCR junk before ``normalize_text`` runs.

    Do not strip ``l`` here — ``normalize_text`` turns a single trailing ``l``
    into ``!`` while preserving double-``l`` verbs (``fell!``, ``Whirlpool``).
    """
    if not text:
        return text
    return re.sub(r"[_:]+$", "", text)


def _apply_phrase_fixes(text: str) -> str:
    for pattern, repl in _PHRASE_FIXES:
        text = pattern.sub(repl, text)
    return text


def _split_mons_list(mons_raw: str) -> list[str]:
    """Split ``'Kommo-o and Raichu'`` / ``'Raichu'`` into display names."""
    mons_raw = _strip_trailing_punct(mons_raw).strip()
    if not mons_raw:
        return []
    parts = re.split(r"\s+and\s+", mons_raw, maxsplit=1, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


def _fuzzy_mons_list(
    names: list[str],
    *,
    species_hints: Sequence[str] | None = None,
) -> list[str]:
    vocab = _load_species_vocab()
    extra = [to_id_str(h) for h in (species_hints or []) if h]
    out: list[str] = []
    for name in names:
        fixed_id = _fuzzy_vocab_id(name, vocab, cutoff=0.68, extra=extra)
        if fixed_id and _norm_token(name) != fixed_id:
            out.append(_display_name_for_id(fixed_id, name))
        else:
            out.append(name)
    return out


def _trim_sentout_garbage(
    mons_raw: str, *, species_hints: Sequence[str] | None = None
) -> str:
    """Drop trailing trainer-name OCR junk after the species (e.g. 'Charizard the Teenyl pierre')."""
    mons_raw = _strip_trailing_punct(mons_raw).strip()
    if not mons_raw:
        return mons_raw
    vocab = _load_species_vocab()
    extra = [to_id_str(h) for h in (species_hints or []) if h]
    fixed_id = _fuzzy_vocab_id(mons_raw, vocab, cutoff=0.68, extra=extra)
    if fixed_id:
        return _display_name_for_id(fixed_id, mons_raw)
    words = mons_raw.split()
    for n in range(len(words), 0, -1):
        chunk = " ".join(words[:n])
        fixed_id = _fuzzy_vocab_id(chunk, vocab, cutoff=0.68, extra=extra)
        if fixed_id:
            return _display_name_for_id(fixed_id, chunk)
    return mons_raw


def _fuzzy_sent_out_line(
    text: str, *, species_hints: Sequence[str] | None = None
) -> str:
    m = re.match(r"(?i)(?P<pre>.+?\s+sent\s+out\s+)(?P<mons>.+)$", text)
    if not m:
        m = re.match(r"(?i)(?P<pre>^sent\s+out\s+)(?P<mons>.+)$", text)
    if not m:
        m = re.match(r"(?i)(?P<pre>go!\s*)(?P<mons>.+)$", text)
    if not m:
        return text
    names = _split_mons_list(m.group("mons"))
    if not names:
        return text
    fixed = [
        _trim_sentout_garbage(n, species_hints=species_hints) for n in names
    ]
    fixed = _fuzzy_mons_list(fixed, species_hints=species_hints)
    if fixed == names:
        return text
    body = " and ".join(fixed)
    return m.group("pre") + body + "!"


def _fuzzy_move_in_line(text: str, *, move_hints: Sequence[str] | None = None) -> str:
    m = re.search(r"(?i)(.+?\s+used\s+)(.+)$", text)
    if not m:
        return text
    prefix, move_raw = m.group(1), _strip_trailing_punct(m.group(2))
    vocab = _load_move_vocab()
    extra = [to_id_str(h) for h in (move_hints or []) if h]
    fixed_id = _fuzzy_vocab_id(move_raw, vocab, cutoff=0.68, extra=extra)
    if not fixed_id:
        return text
    # Reconstruct a human-readable move name from the id (parser re-normalizes).
    move_display = move_raw
    if _norm_token(move_raw) != fixed_id:
        move_display = fixed_id.replace("-", " ").title()
    return prefix + move_display


def _fuzzy_species_subject(text: str, *, species_hints: Sequence[str] | None) -> str:
    """Snap a garbled subject name using known on-field / team species."""
    if not species_hints:
        return text
    # Trace copies an ability name from another mon — don't rewrite the subject.
    if re.search(r"(?i)\btraced\b", text):
        return text
    # "It's super/not very effective …" — the subject is "It", not a species.
    if re.match(r"(?i)^it['’]?s\s+", text):
        return text

    hint_ids = [to_id_str(s) for s in species_hints if s]
    if not hint_ids:
        return text

    def fix_subject(raw: str) -> str:
        name, is_opponent = _split_subject(raw)
        if not name or len(_norm_token(name)) < 3:
            return raw
        key = _fuzzy_vocab_id(name, frozenset(hint_ids), cutoff=0.65, extra=hint_ids)
        if not key:
            return raw
        fixed = _display_name_for_id(key, name)
        if is_opponent:
            return f"The opposing {fixed}"
        return fixed

    for pattern in (
        r"(?i)(?P<subject>.+?)'s\s+",
        r"(?i)(?P<subject>.+?)\s+fainted",
        r"(?i)(?P<subject>.+?)\s+used\s+",
        r"(?i)(?P<subject>.+?)\s+protected\s+itself",
        r"(?i)(?P<subject>.+?)\s+(?:was|is)\s+(?:paralyzed|burned|poisoned|badly\s+poisoned|frozen)",
        r"(?i)(?P<subject>.+?)\s+fell\s+asleep",
        r"(?i)(?P<subject>.+?)'s\s+.+\s+reacting\s+to\s+",
        r"(?i)(?P<subject>.+?)\s+(?:has\s+)?mega[\s\-]?evolved",
    ):
        m = re.match(pattern, text)
        if m:
            subj = m.group("subject")
            fixed = fix_subject(subj)
            if fixed != subj:
                return text[: m.start("subject")] + fixed + text[m.end("subject") :]
    return text


def refine_ocr_log_text(
    text: str | None,
    *,
    species_hints: Sequence[str] | None = None,
    move_hints: Sequence[str] | None = None,
) -> str:
    """Post-OCR cleanup: phrase fixes, trailing-garbage strip, fuzzy species/move snap.

    Call this on raw EasyOCR output *before* ``parse_string``. ``species_hints``
    should list every species currently on field or in either team's roster so
    garbled names ("The opposic Beedrill") resolve correctly.
    """
    if not text:
        return ""
    text = text.replace("\u2019", "'").replace("`", "'")
    text = re.sub(r"\s+", " ", text).strip()
    text = _apply_phrase_fixes(text)
    text = _sanitize_trailing_ocr(text)
    text = normalize_text(text)
    text = _fuzzy_species_subject(text, species_hints=species_hints)
    text = _fuzzy_sent_out_line(text, species_hints=species_hints)
    text = _fuzzy_move_in_line(text, move_hints=move_hints)
    return text.strip()


# Backwards-compatible alias (older callers / tests).
def _normalize(text: str) -> str:
    return normalize_text(text)


def _strip_trailing_punct(text: str) -> str:
    return text.strip().rstrip("!.").strip()


def _split_subject(raw: str) -> tuple[str, bool]:
    """Return (clean_name, is_opponent) after stripping opponent prefixes."""
    name = raw.strip()
    lowered = name.lower()
    is_opponent = False
    for prefix in _OPPONENT_PREFIXES:
        if lowered.startswith(prefix):
            name = name[len(prefix) :].strip()
            is_opponent = True
            break
    return name, is_opponent


def _stat_key(token: str) -> str | None:
    token = _strip_trailing_punct(token).strip().replace("'", "")
    if not token:
        return None
    key = _STAT_KEYS.get(token)
    if key is not None:
        return key
    # Leniency: collapse spaces / dots / colons (e.g. "sp.atk", "sp:atk", "spatk").
    squashed = token.replace(".", "").replace(":", "").replace(" ", "")
    for name, mapped in _STAT_KEYS.items():
        if name.replace(".", "").replace(" ", "") == squashed:
            return mapped
    return None


def _resolve_stats(stats_blob: str, *, strict: bool = False) -> list[str]:
    """Split a stats phrase ('Attack and Speed') into Showdown stat keys.

    With ``strict=True`` every chunk must map to a stat or the result is empty;
    used when guessing where a dropped-apostrophe subject ends.
    """
    blob = stats_blob.lower().replace(" and ", ",").replace("&", ",")
    keys: list[str] = []
    for chunk in blob.split(","):
        if not chunk.strip():
            continue
        key = _stat_key(chunk)
        if key is None:
            if strict:
                return []
            continue
        if key not in keys:
            keys.append(key)
    return keys


def _parse_stat_change(norm: str) -> dict[str, Any] | None:
    if "rose" not in norm and "fell" not in norm:
        return None
    # Ignore "won't go any higher/lower" no-op messages.
    if "go any higher" in norm or "go any lower" in norm or "can't go" in norm:
        return None

    adverbs = r"(?:sharply|harshly|drastically|severely)"
    structured = re.match(
        rf"^(?P<subject>.+?)'s\s+(?P<stats>.+?)\s+"
        rf"(?:(?P<adv_before>{adverbs})\s+)?"
        rf"(?P<verb>rose|fell)!?"
        rf"(?:\s+(?P<adv_after>{adverbs}))?"
        rf"\s*$",
        norm,
        re.IGNORECASE,
    )
    if structured:
        verb = structured.group("verb").lower()
        sign = 1 if verb == "rose" else -1
        adv = structured.group("adv_before") or structured.group("adv_after") or ""
        magnitude = _MAGNITUDE_ADVERBS.get(adv.lower(), 1) if adv else 1
        stats = _resolve_stats(structured.group("stats"))
        if stats:
            target, is_opponent = _split_subject(structured.group("subject"))
            if target:
                return {
                    "type": "stat_boost",
                    "target": to_id_str(target),
                    "target_name": target,
                    "is_opponent": is_opponent,
                    "stats": stats,
                    "amount": sign * magnitude,
                }

    sign = 1 if "rose" in norm else -1
    magnitude = 1
    for adverb, value in _MAGNITUDE_ADVERBS.items():
        if adverb in norm:
            magnitude = value
            break

    # Remove verbs/adverbs to isolate "<subject>'s <stats>".
    head = re.sub(r"\b(rose|fell|sharply|drastically|harshly|severely)\b", " ", norm)
    head = _strip_trailing_punct(re.sub(r"\s+", " ", head).strip())

    subject_blob = head
    stats_blob = ""
    poss = re.match(r"(?P<subject>.+?)'s\s+(?P<stats>.+)$", head)
    if poss:
        subject_blob = poss.group("subject")
        stats_blob = poss.group("stats")
    else:
        # Possessive apostrophe likely dropped by OCR: the stats are the longest
        # trailing run of tokens that cleanly resolve to stat names.
        tokens = head.split()
        for start in range(1, len(tokens)):
            candidate = " ".join(tokens[start:])
            if _resolve_stats(candidate, strict=True):
                subject_blob = " ".join(tokens[:start]).strip()
                stats_blob = candidate
                break

    stats = _resolve_stats(stats_blob)
    if not stats:
        return None

    target, is_opponent = _split_subject(subject_blob)
    if not target:
        return None
    return {
        "type": "stat_boost",
        "target": to_id_str(target),
        "target_name": target,
        "is_opponent": is_opponent,
        "stats": stats,
        "amount": sign * magnitude,
    }


def _parse_faint(norm: str) -> dict[str, Any] | None:
    # Tolerate OCR garbage glued onto "fainted" (e.g. "faintedl") by not requiring
    # a trailing word boundary after the verb.
    m = re.match(r"(?P<subject>.+?)\s+fainted", norm, re.IGNORECASE)
    if not m:
        return None
    target, is_opponent = _split_subject(m.group("subject"))
    if not target:
        return None
    return {
        "type": "faint",
        "target": to_id_str(target),
        "target_name": target,
        "is_opponent": is_opponent,
    }


def _parse_status_tick(norm: str) -> dict[str, Any] | None:
    """End-of-turn burn/poison chip (OCR often scrambles word order)."""
    low = norm.lower()
    status: str | None = None
    if "burn" in low:
        status = "brn_tick"
    elif "poison" in low:
        status = "psn_tick"
    if not status:
        return None
    if not re.search(r"\bhurt\b", low):
        return None
    if not re.search(
        r"(?:was|is)\s+hurt by (?:its|it's|their) (?:burn|poisoning)",
        low,
    ) and not re.search(r"was by (?:its|it's|their) (?:burn|poisoning)", low):
        return None
    m = re.match(
        r"(?P<subject>.+?)\s+(?:was|is)\s+(?:hurt by (?:its|it's|their) (?:burn|poisoning)|by (?:its|it's|their) (?:burn|poisoning)!?\s+hurt)",
        norm,
        re.IGNORECASE,
    )
    if not m:
        m = re.match(
            r"(?P<subject>.+?)\s+(?:was|is)\s+hurt by (?:its|it's|their) (?:burn|poisoning)",
            norm,
            re.IGNORECASE,
        )
    if not m:
        return None
    target, is_opponent = _split_subject(m.group("subject"))
    if not target:
        return None
    return {
        "type": "flavor",
        "kind": "status_damage",
        "status_tick": status,
        "target": to_id_str(target),
        "target_name": target,
        "is_opponent": is_opponent,
    }


def _parse_flavor(norm: str) -> dict[str, Any] | None:
    """Informational lines that do not mutate battle state (still acknowledged)."""
    tick = _parse_status_tick(norm)
    if tick:
        return tick
    if re.search(r"(?i)\b(?:super|not\s+very|mostly)\s+effective\b", norm):
        return {"type": "flavor", "kind": "effectiveness"}
    if re.search(r"(?i)damaged by (?:the )?recoil", norm):
        return {"type": "flavor", "kind": "recoil"}
    if re.search(r"(?i)(?:avoided|evaded)\s+(?:the\s+)?attack", norm):
        m = re.match(
            r"(?P<subject>.+?)\s+(?:avoided|evaded)\s+(?:the\s+)?attack",
            norm,
            re.IGNORECASE,
        )
        if m:
            target, is_opponent = _split_subject(m.group("subject"))
            if target:
                return {
                    "type": "flavor",
                    "kind": "avoid",
                    "target": to_id_str(target),
                    "target_name": target,
                    "is_opponent": is_opponent,
                }
        return {"type": "flavor", "kind": "avoid"}
    if re.search(r"(?i)\bcritical\s+hit\b", norm):
        return {"type": "flavor", "kind": "crit"}
    if re.search(r"(?i)\b(?:hit|hits)\s+\d+\s+times?\b", norm):
        return {"type": "flavor", "kind": "multihit"}
    m = re.match(
        r"(?P<subject>.+?)'s\s+(?P<item>.+?)\s+lessened the damage it took",
        norm,
        re.IGNORECASE,
    )
    if m:
        subject, is_opponent = _split_subject(m.group("subject"))
        item = _strip_trailing_punct(m.group("item"))
        if subject and item:
            return {
                "type": "flavor",
                "kind": "item_reduce",
                "target": to_id_str(subject),
                "target_name": subject,
                "is_opponent": is_opponent,
                "item": to_id_str(item),
                "item_name": item,
            }
    if re.search(r"(?i)\b(forfeit|battle has ended)\b", norm):
        return {"type": "flavor", "kind": "battle_end"}
    return None


def _parse_sent_out(norm: str) -> dict[str, Any] | None:
    """Lead / replacement send-out lines.

    Opponent: ``Logoo sent out Kommo-o and Raichu!`` / ``Logoo sent out Raichu!``
    Player: ``Go! Ninetales and Sinistcha!`` / ``Go! Ninetales!``
    OCR may drop the trainer prefix: ``sent out Charizard the Teenyl pierre``.
    """
    is_opponent = True
    m = re.match(r"(?P<trainer>.+?)\s+sent\s+out\s+(?P<mons>.+)$", norm, re.IGNORECASE)
    if not m:
        m = re.match(r"(?P<trainer>.+?)\s+sentout\s+(?P<mons>.+)$", norm, re.IGNORECASE)
    if not m:
        m = re.match(r"^sent\s+out\s+(?P<mons>.+)$", norm, re.IGNORECASE)
        is_opponent = True
    if not m:
        m = re.match(r"go!\s*(?P<mons>.+)$", norm, re.IGNORECASE)
        is_opponent = False
    if not m:
        return None
    names = _split_mons_list(m.group("mons"))
    if not names:
        return None
    return {
        "type": "sent_out",
        "is_opponent": is_opponent,
        "species": [to_id_str(n) for n in names],
        "species_names": names,
    }


def _parse_two_turn_move(norm: str) -> dict[str, Any] | None:
    """Semi-invulnerable / two-turn moves (Fly, Dig, etc.)."""
    rules = (
        r"(?P<subject>.+?)\s+(?:vanished instantly|flew high|flew up|was hurled into the air|burrowed its way under the ground|hid underwater|tightened its focus)",
    )
    for pattern in rules:
        m = re.match(pattern, norm, re.IGNORECASE)
        if not m:
            continue
        target, is_opponent = _split_subject(m.group("subject"))
        if not target:
            continue
        low = norm.lower()
        volatile = "twoturn"
        if "flew" in low or "vanished" in low or "hurled" in low:
            volatile = "fly"
        return {
            "type": "volatile",
            "target": to_id_str(target),
            "target_name": target,
            "is_opponent": is_opponent,
            "volatile": volatile,
            "active": True,
        }
    return None


def _parse_trace(norm: str) -> dict[str, Any] | None:
    """Trace ability copy (log or mid-battle banner text)."""
    m = re.search(
        r"(?P<subject>.+?)\s+traced\s+(?P<donor>.+?)['']s\s+(?P<ability>.+?)$",
        norm,
        re.IGNORECASE,
    )
    if not m:
        return None
    subject, is_opponent = _split_subject(m.group("subject"))
    ability = _strip_trailing_punct(m.group("ability"))
    if not subject or not ability:
        return None
    name_id = to_id_str(ability)
    abilities = _ability_ids()
    if name_id not in abilities:
        return None
    return {
        "type": "ability_item",
        "subtype": "ability",
        "holder": to_id_str(subject),
        "holder_name": subject,
        "is_opponent": is_opponent,
        "name": ability,
        "name_id": name_id,
        "source": "trace",
    }


def _parse_hospitality(norm: str) -> dict[str, Any] | None:
    """Hospitality heal on switch-in."""
    m = re.search(
        r"(?P<subject>.+?)['']s\s+hospitality\s+(?:restored|healed)",
        norm,
        re.IGNORECASE,
    )
    if not m:
        return None
    subject, is_opponent = _split_subject(m.group("subject"))
    if not subject:
        return None
    return {
        "type": "flavor",
        "kind": "hospitality",
        "target": to_id_str(subject),
        "target_name": subject,
        "is_opponent": is_opponent,
    }


def _parse_mega(norm: str) -> dict[str, Any] | None:
    # Classic: "Staraptor has Mega Evolved into Mega Staraptor!"
    m = re.match(r"(?P<subject>.+?)\s+(?:has\s+)?mega[\s\-]?evolved", norm, re.IGNORECASE)
    stone: str | None = None
    if not m:
        # Champions mega-stone activation (often the only line we catch during the
        # animation): "The opposing Raichu's Raichunite Y is reacting to Logoo's Omni Ring!"
        m = re.match(
            r"(?P<subject>.+?)'s\s+(?P<stone>.+?)\s+(?:is\s+)?reacting\s+to\s+.+\bomni\s*ring",
            norm,
            re.IGNORECASE,
        )
        if m:
            stone = _strip_trailing_punct(m.group("stone"))
    if not m:
        return None
    target, is_opponent = _split_subject(m.group("subject"))
    if not target:
        return None
    event: dict[str, Any] = {
        "type": "mega_evolve",
        "target": to_id_str(target),
        "target_name": target,
        "is_opponent": is_opponent,
    }
    if stone:
        event["stone"] = stone
        event["stone_id"] = to_id_str(stone)
    return event


def _parse_move(norm: str) -> dict[str, Any] | None:
    m = re.match(r"(?P<subject>.+?)\s+used\s+(?P<move>.+?)$", norm)
    if not m:
        return None
    user, is_opponent = _split_subject(m.group("subject"))
    move = _strip_trailing_punct(m.group("move"))
    if not user or not move:
        return None
    return {
        "type": "move",
        "user": to_id_str(user),
        "user_name": user,
        "is_opponent": is_opponent,
        "move": to_id_str(move),
        "move_name": move,
    }


def _parse_protect(norm: str) -> dict[str, Any] | None:
    # Protect-family success line, e.g. "Garchomp protected itself!" (also Detect,
    # King's Shield, Spiky Shield). This is the only signal that a Protect actually
    # *activated*; "X used Protect" fires even when it fails, so we key off this.
    m = re.match(r"(?P<subject>.+?)\s+protected\s+itself", norm, re.IGNORECASE)
    if not m:
        return None
    subject, is_opponent = _split_subject(m.group("subject"))
    if not subject:
        return None
    return {
        "type": "protect",
        "target": to_id_str(subject),
        "target_name": subject,
        "is_opponent": is_opponent,
    }


def _parse_protect_fail(norm: str) -> dict[str, Any] | None:
    """Protect-family failure — resets the consecutive-success counter in the tracker.

    Subject-specific lines are preferred. A bare ``But it failed!`` (common after
    ``X used Protect!`` in SV) is also emitted; the tracker resolves it via a
    short-lived pending-protect queue keyed off recent protect move lines.
    """
    low = norm.lower()
    m = re.match(
        r"(?P<subject>.+?)\s+(?:couldn't|could not)\s+(?:fully\s+)?protect",
        norm,
        re.IGNORECASE,
    )
    if not m:
        m = re.match(
            r"(?P<subject>.+?)\s+failed\s+to\s+protect",
            norm,
            re.IGNORECASE,
        )
    if m:
        subject, is_opponent = _split_subject(m.group("subject"))
        if not subject:
            return None
        return {
            "type": "protect_fail",
            "target": to_id_str(subject),
            "target_name": subject,
            "is_opponent": is_opponent,
        }
    if re.match(r"^but it failed!?$", low):
        return {"type": "protect_fail"}
    return None


def _parse_weather(norm: str) -> dict[str, Any] | None:
    low = norm.lower()
    if "effects of the weather disappeared" in low:
        return {"type": "weather", "weather": ""}
    if re.search(
        r"(?:the\s+)?(?:snow|rain|sandstorm|hail|sunlight|sun|weather)\s+stopped",
        low,
    ):
        return {"type": "weather", "weather": ""}
    for fragment, weather_id in _WEATHER_RULES:
        if fragment in low:
            return {"type": "weather", "weather": weather_id}
    return None


def _parse_terrain(norm: str) -> dict[str, Any] | None:
    low = norm.lower()
    for fragment, terrain_id in _TERRAIN_RULES:
        if fragment in low and (
            "set" in low or "covered" in low or "got weird" in low or "terrain" in low
        ):
            return {"type": "terrain", "terrain": terrain_id}
    return None


def _parse_field_effect(norm: str) -> dict[str, Any] | None:
    """Field-wide effects (Trick Room, etc.)."""
    low = norm.lower()
    if "trick room" in low:
        if any(
            frag in low
            for frag in (
                "twisted the dimensions",
                "dimensions were twisted",
                "turned the battlefield",
                "has begun",
                "was set",
                "started",
            )
        ):
            return {"type": "field_effect", "effect": "trick_room", "active": True}
        if any(
            frag in low
            for frag in (
                "returned to normal",
                "wore off",
                "ended",
                "is over",
                "no longer",
            )
        ):
            return {"type": "field_effect", "effect": "trick_room", "active": False}
    if "twisted the dimensions" in low or "dimensions were twisted" in low:
        return {"type": "field_effect", "effect": "trick_room", "active": True}
    if "dimensions returned to normal" in low or "twisted themselves back to normal" in low:
        return {"type": "field_effect", "effect": "trick_room", "active": False}
    return None


def _parse_side_condition(norm: str) -> dict[str, Any] | None:
    """Side-wide conditions from log text (Safeguard, Toxic Spikes, etc.)."""
    low = norm.lower()
    rules: list[tuple[str, str, bool, bool]] = [
        (r"opposing side became cloaked in a mystical veil", "safeguard", True, True),
        (r"(?:your|the) team became cloaked in a mystical veil", "safeguard", False, True),
        (r"opposing side is protected by safeguard", "safeguard", True, True),
        (r"(?:your|the) team is protected by safeguard", "safeguard", False, True),
        (
            r"toxic spikes were scattered (?:on the ground )?around (?:the )?opposing",
            "toxicspikes",
            True,
            True,
        ),
        (
            r"poison spikes were scattered (?:on the ground )?around (?:the )?opposing",
            "toxicspikes",
            True,
            True,
        ),
        (
            r"toxic spikes were scattered (?:on the ground )?around (?:your|the) team",
            "toxicspikes",
            False,
            True,
        ),
        (
            r"poison spikes were scattered (?:on the ground )?around (?:your|the) team",
            "toxicspikes",
            False,
            True,
        ),
        (
            r"(?:the )?opposing team was surrounded by toxic spikes",
            "toxicspikes",
            True,
            True,
        ),
        (
            r"(?:your|the) team was surrounded by toxic spikes",
            "toxicspikes",
            False,
            True,
        ),
        (
            r"toxic spikes disappeared from around (?:your|the) team",
            "toxicspikes",
            False,
            False,
        ),
        (
            r"(?:the )?opposing team'?s toxic spikes disappeared",
            "toxicspikes",
            True,
            False,
        ),
    ]
    for pattern, condition, is_opponent, active in rules:
        if re.search(pattern, low):
            return {
                "type": "side_condition",
                "condition": condition,
                "is_opponent": is_opponent,
                "active": active,
            }
    return None


def _parse_status(norm: str) -> dict[str, Any] | None:
    # Champions uses both "was burned" and "is frozen solid" phrasings; OCR may
    # also drop "solid" or misread "was" as "is".
    rules = [
        (r"(?P<subject>.+?)\s+(?:was|is)\s+badly\s+poisoned", "tox"),
        (r"(?P<subject>.+?)\s+(?:was|is)\s+poisoned(?:\s+by\s+(?:the\s+)?toxic spikes)?", "psn"),
        (r"(?P<subject>.+?)\s+(?:was|is)\s+paralyzed", "par"),
        (r"(?P<subject>.+?)\s+(?:was|is|got)\s+burned", "brn"),
        (r"(?P<subject>.+?)\s+(?:was|is)\s+frozen(?:\s+solid)?", "frz"),
        (r"(?P<subject>.+?)\s+fell\s+asleep", "slp"),
    ]
    for pattern, status in rules:
        m = re.match(pattern, norm)
        if m:
            target, is_opponent = _split_subject(m.group("subject"))
            if target:
                return {
                    "type": "status",
                    "target": to_id_str(target),
                    "target_name": target,
                    "is_opponent": is_opponent,
                    "status": status,
                }
    return None


def _parse_volatile(norm: str) -> dict[str, Any] | None:
    """Slot volatiles from log lines (Taunt, etc.).

    Champions: ``"Sinistcha fell for the taunt!"`` (OCR often trails ``tauntl``;
    ``normalize_text`` turns that into ``taunt!``). Also
    ``"Ceruledge can't use Bulk Up after the taunt!"``.
    """
    rules = [
        # Start
        (r"(?P<subject>.+?)\s+fell\s+for\s+the\s+taunt", "taunt", True),
        # Failure line still proves the mon is taunted (and names them).
        (
            r"(?P<subject>.+?)\s+can'?t\s+use\s+.+?\s+after\s+the\s+taunt",
            "taunt",
            True,
        ),
        # End — Champions prints "Sinistcha shook off the taunt!" when Taunt expires.
        (r"(?P<subject>.+?)\s+shook\s+off\s+(?:the\s+)?taunt", "taunt", False),
        (r"(?P<subject>.+?)\s+(?:is\s+)?no\s+longer\s+taunted", "taunt", False),
        (r"(?P<subject>.+?)\s+(?:is\s+)?free\s+from\s+(?:the\s+)?taunt", "taunt", False),
        # Taunt user's move ended (clears taunt on victims in singles; harmless discard).
        (r"(?P<subject>.+?)'s\s+taunt\s+wore\s+off", "taunt", False),
        # Encore
        (r"(?P<subject>.+?)\s+must\s+do\s+an\s+encore", "encore", True),
        (r"(?P<subject>.+?)\s+fell\s+for\s+the\s+encore", "encore", True),
        (r"(?P<subject>.+?)\s+(?:is\s+)?no\s+longer\s+encored", "encore", False),
        (r"(?P<subject>.+?)'s\s+encore\s+(?:ended|wore\s+off)", "encore", False),
    ]
    for pattern, volatile, active in rules:
        m = re.match(pattern, norm, re.IGNORECASE)
        if not m:
            continue
        target, is_opponent = _split_subject(m.group("subject"))
        if not target:
            continue
        return {
            "type": "volatile",
            "target": to_id_str(target),
            "target_name": target,
            "is_opponent": is_opponent,
            "volatile": volatile,
            "active": active,
        }
    return None


_ABILITY_IDS: set[str] | None = None


def _ability_ids() -> set[str]:
    """All gen-9 ability ids (from the pokedex), used to tell abilities from items.

    The mid-screen banner ("X's Y") doesn't say whether Y is an ability or an
    item, so we classify by membership: abilities form a closed set derivable
    from the pokedex; anything else is treated as a held item.
    """
    global _ABILITY_IDS
    if _ABILITY_IDS is None:
        ids: set[str] = set()
        try:
            from poke_env.data import GenData

            for entry in GenData.from_gen(9).pokedex.values():
                for ability in (entry.get("abilities") or {}).values():
                    if ability:
                        ids.add(to_id_str(ability))
        except Exception:
            pass
        _ABILITY_IDS = ids
    return _ABILITY_IDS


def _parse_ability_activation(norm: str) -> dict[str, Any] | None:
    """Ability trigger lines in the battle log (e.g. Flash Fire boost)."""
    # Flash Fire: "The power of Ceruledge's Fire-type moves rose!" (OCR: pover/rosel).
    m_ff = re.search(
        r"(?i)the\s+power\s+of\s+(?P<subject>.+?)'s\s+fire[\-\s]?type\s+moves\s+rose",
        norm,
    )
    if m_ff:
        holder, is_opponent = _split_subject(m_ff.group("subject"))
        if holder:
            return {
                "type": "ability_item",
                "subtype": "ability",
                "holder": to_id_str(holder),
                "holder_name": holder,
                "is_opponent": is_opponent,
                "name": "Flash Fire",
                "name_id": "flashfire",
            }

    patterns = (
        r"(?P<subject>.+?)'s\s+(?P<ability>.+?)\s+(?:boosted|raised|rose|was activated|activated)",
        r"the\s+(?P<ability>.+?)\s+(?:boosted|raised)\s+(?:the power of\s+)?(?P<subject>.+?)['']s",
    )
    for pattern in patterns:
        m = re.search(pattern, norm, flags=re.IGNORECASE)
        if not m:
            continue
        holder, is_opponent = _split_subject(m.group("subject"))
        name = _strip_trailing_punct(m.group("ability"))
        if not holder or not name:
            continue
        name_id = to_id_str(name)
        abilities = _ability_ids()
        if name_id not in abilities and name_id.startswith("s") and name_id[1:] in abilities:
            name_id = name_id[1:]
            name = name[1:].lstrip() if name.lower().startswith("s") else name
        if name_id not in abilities:
            continue
        return {
            "type": "ability_item",
            "subtype": "ability",
            "holder": to_id_str(holder),
            "holder_name": holder,
            "is_opponent": is_opponent,
            "name": name,
            "name_id": name_id,
        }
    return None


# Order matters: weather/terrain are field-wide; sent_out before status/move.
# Flavor lines (effectiveness / recoil) are acknowledged but do not mutate state.
_PARSERS = (
    _parse_weather,
    _parse_terrain,
    _parse_field_effect,
    _parse_side_condition,
    _parse_stat_change,
    _parse_faint,
    _parse_sent_out,
    _parse_mega,
    _parse_protect,
    _parse_protect_fail,
    _parse_status,
    _parse_volatile,
    _parse_two_turn_move,
    _parse_trace,
    _parse_hospitality,
    _parse_ability_activation,
    _parse_move,
    _parse_flavor,
)


def parse_ability_item_popup(
    text: str | None,
    *,
    banner_side: str | None = None,
) -> dict[str, Any] | None:
    """Parse a mid-screen ability/item banner ("<Holder>'s <Name>").

    Returns an ``ability_item`` event with ``subtype`` ("ability" or "item").
    Tolerates OCR noise like ``Incineroar' $ Intimidate``, ``Kingambits Pressure``,
    and leading junk (``= Ninetales's ...``).

    ``banner_side`` (``"left"`` / ``"right"``) sets ``is_opponent`` when the
    holder line lacks an explicit "The opposing" prefix.
    """
    if not text:
        return None
    cleaned = text.replace("\u2019", "'").replace("`", "'")
    cleaned = re.sub(r"'\s*[\$sS]?\s+", "'s ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"^[^A-Za-z'\"]+", "", cleaned)

    holder_raw: str | None = None
    name_raw: str | None = None
    m = re.match(r"(?P<holder>.+?)['’]s\s+(?P<name>.+)$", cleaned)
    if m:
        holder_raw, name_raw = m.group("holder"), m.group("name")
    else:
        # Missing apostrophe: "Kingambits Pressure" (require known ability name).
        m2 = re.match(r"(?P<holder>[A-Za-z][A-Za-z\-]*?)s\s+(?P<name>.+)$", cleaned)
        if m2:
            name_try = _strip_trailing_punct(m2.group("name"))
            if to_id_str(name_try) in _ability_ids():
                holder_raw, name_raw = m2.group("holder"), name_try

    if not holder_raw or not name_raw:
        return None

    holder, is_opponent = _split_subject(holder_raw)
    name = _strip_trailing_punct(name_raw)
    name = re.sub(r"(?i)^s\s+", "", name).strip()
    if not holder or len(name) < 3:
        return None

    if banner_side == "right" and not is_opponent:
        is_opponent = True
    elif banner_side == "left" and not any(
        holder_raw.lower().startswith(p) for p in _OPPONENT_PREFIXES
    ):
        is_opponent = False

    name_id = to_id_str(name)
    abilities = _ability_ids()
    if name_id not in abilities and name_id.startswith("s") and name_id[1:] in abilities:
        name_id = name_id[1:]
        name = name[1:].lstrip() if name.lower().startswith("s") else name
    if not name_id:
        return None
    subtype = "ability" if name_id in abilities else "item"
    return {
        "type": "ability_item",
        "subtype": subtype,
        "holder": to_id_str(holder),
        "holder_name": holder,
        "is_opponent": is_opponent,
        "name": name,
        "name_id": name_id,
    }


def parse_string(
    text: str | None,
    *,
    species_hints: Sequence[str] | None = None,
    move_hints: Sequence[str] | None = None,
    raw: bool = False,
) -> dict[str, Any] | None:
    """Parse a single battle-log line into an event dict, or ``None``.

    Lenient to OCR noise: case-insensitive, tolerates missing punctuation and a
    dropped possessive apostrophe. Unless ``raw=True``, runs ``refine_ocr_log_text``
    first (phrase fixes + fuzzy species/move snap).
    """
    if not text:
        return None
    norm = text if raw else refine_ocr_log_text(
        text, species_hints=species_hints, move_hints=move_hints
    )
    if not norm:
        return None
    for parser in _PARSERS:
        event = parser(norm)
        if event is not None:
            return event
    return None
