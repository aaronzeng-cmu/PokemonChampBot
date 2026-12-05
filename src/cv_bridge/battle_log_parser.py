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
    # EasyOCR sometimes separates the possessive suffix into ``' s``.  Repair
    # the grammar before subject fuzzy-matching so the trailing ``s`` is not
    # mistaken for part of the species name (``Ninetales' s`` -> Ninetales's).
    (re.compile(r"(?i)'\s+s\b"), "'s"),
    (re.compile(r"(?i)'\s*\$\s*"), "'s "),
    (re.compile(r"(?i)\bthe opposic\b"), "The opposing"),
    (re.compile(r"(?i)^[’']?he\s+opposing\b"), "The opposing"),
    (re.compile(r"(?i)^ne\s+opposing\b"), "The opposing"),
    (re.compile(r"(?i)^Ile\s+opposing\b"), "The opposing"),
    (re.compile(r"(?i)\bthe opposin\b"), "The opposing"),
    (re.compile(r"(?i)\bthe opposi\b"), "The opposing"),
    (re.compile(r"(?i)\bthe oppos\b"), "The opposing"),
    (re.compile(r"(?i)\bopposic\b"), "opposing"),
    (re.compile(r"(?i)\bthe foe s\b"), "The foe's"),
    (re.compile(r"(?i)\bcant\b"), "can't"),
    # Only fix "Its" -> "It's" for effectiveness lines; leave "its burn/poisoning" alone.
    (
        re.compile(r"(?i)\bIts(?=\s+(?:super|not\s+very|mostly)\s+(?:in)?effective)"),
        "It's",
    ),
    (re.compile(r"(?i)\bZe opposing\b"), "The opposing"),
    (re.compile(r"(?i)\binstantlyl\b"), "instantly"),
    (re.compile(r"(?i)\bIrcineroar\b"), "Incineroar"),
    (re.compile(r"(?i)\bNineraTes\b"), "Ninetales"),
    (re.compile(r"(?i)\bECeruledge\b"), "Ceruledge"),
    # EasyOCR regularly reads the fixed player switch-in prefix ``Go!`` as
    # ``Gol`` or ``Got``. Normalize the template once instead of special-casing
    # species.
    (re.compile(r"(?i)^Gol(?=\s+[A-Za-z])"), "Go!"),
    (re.compile(r"(?i)^Got(?=\s+[A-Za-z])"), "Go!"),
    (re.compile(r"(?i)\s+&nd\s+"), " and "),
    (re.compile(r"(?i)\btarted\s+to\b"), "started to"),
    # Digit-for-letter: "Kommo-0" from EasyOCR on the hyphenated name.
    (re.compile(r"(?i)\bKommo[- ]?0\b"), "Kommo-o"),
    (re.compile(r"(?i)\bshook off the tauntl\b"), "shook off the taunt"),
    (re.compile(r"(?i)\bFlash Firel\b"), "Flash Fire"),
    (re.compile(r"(?i)\bsentout\b"), "sent out"),
    (re.compile(r"(?i)\bpoisoningl\b"), "poisoning"),
    (re.compile(r"(?i)\bencorel\b"), "encore"),
    (re.compile(r"(?i)\bsuper\s+eftective\b"), "super effective"),
    (re.compile(r"(?i)\balntedl?\b"), "fainted"),
    (re.compile(r"(?i)\bfantedl?\b"), "fainted"),
    (re.compile(r"(?i)\bralntedl?\b"), "fainted"),
    # The faint subtitle can lose the leading f and glue to the species through
    # an underscore ("Ninetale_Aalintedl"). Preserve the subject boundary.
    (re.compile(r"(?i)[_ ]+a?alintedl?\b"), " fainted"),
    (re.compile(r"(?i)\ballthe\b"), "all the"),
    (re.compile(r"(?i)\bA?Yandstorm\b"), "Sandstorm"),
    (re.compile(r"(?i)\bvore\s+off\b"), "wore off"),
    (re.compile(r"(?i)\bsent\s+ut\b"), "sent out"),
    (re.compile(r"(?i)\baddy\s+Waterl?\b"), "used Muddy Water"),
    (
        re.compile(r"(?i)\b(?:It'?s|Its)\s+sup\s+on\b"),
        "It's super effective on",
    ),
    (
        re.compile(r"(?i)\b(?:It'?s|Its)\s+ective\s+on\b"),
        "It's effective on",
    ),
    (
        re.compile(r"(?i)\bne\s+the\s+center\s+of\s+attentionl?\b"),
        "became the center of attention",
    ),
    (re.compile(r"(?i)\bprotected itselfl\b"), "protected itself"),
    (re.compile(r"(?i)\bprotected itsem\b"), "protected itself"),
    (re.compile(r"(?i)\bprotetted\b"), "protected"),
    (re.compile(r"(?i)\balready asleepk\b"), "already asleep"),
    (re.compile(r"(?i)\bacquracy\b"), "accuracy"),
    (re.compile(r"(?i)^eflect\b"), "Reflect"),
    (re.compile(r"(?i)\bfainte\b"), "fainted"),
    (re.compile(r"(?i)\bbut it failedl\b"), "But it failed"),
    # The two short subtitle chunks can occasionally arrive in reverse order.
    (re.compile(r"(?i)^it\s+failed[!l]?\s+but$"), "But it failed!"),
    (re.compile(r"(?i)\bsnow stoppedl\b"), "snow stopped"),
    # Mid-line triple-l on "fell" — use ``fell!`` so trailing-l normalization
    # does not turn end-of-string ``fell`` into ``fel!``.
    (re.compile(r"(?i)\bfelll\b"), "fell!"),
    (re.compile(r"(?i)\bpover\b"), "power"),
    (re.compile(r"(?i)\bbufteted\b"), "buffeted"),
    (re.compile(r"(?i)\bdrainedl\b"), "drained"),
    # OCR can move the leading ``Sp.`` token to the end of a stat line.
    (
        re.compile(
            r"(?i)^(?P<subject>.+?'s)\s+"
            r"(?P<stat>Atk|Attack|Def|Defense|Defence)\s+"
            r"(?P<adv>sharply|harshly|drastically|severely)\s+"
            r"(?P<verb>rose|fell)[!l]?\s+Sp[.:]?$"
        ),
        r"\g<subject> Sp. \g<stat> \g<verb> \g<adv>!",
    ),
    (
        re.compile(
            r"(?i)^(?P<subject>.+?'s)\s+"
            r"(?P<stat>Atk|Attack|Def|Defense|Defence)\s+"
            r"(?P<verb>rose|fell)\s*"
            r"(?P<adv>sharply|harshly|drastically|severely)?[!l]?\s+Sp[.:]?$"
        ),
        r"\g<subject> Sp. \g<stat> \g<verb> \g<adv>!",
    ),
    # Same subtitle-order artifact for type-reduction Berry messages.
    (
        re.compile(
            r"(?i)^(?P<subject>.+?'s)\s+(?P<item>.+?)\s+"
            r"lessened the damage it took[!l]?\s+Berry$"
        ),
        r"\g<subject> \g<item> Berry lessened the damage it took!",
    ),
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
        raw_id = to_id_str(name)
        contextual_forms = [
            hint for hint in extra
            if raw_id
            and hint != raw_id
            and hint.startswith(raw_id)
            and raw_id not in extra
        ]
        fixed_id = (
            contextual_forms[0]
            if len(contextual_forms) == 1
            else _fuzzy_vocab_id(name, vocab, cutoff=0.68, extra=extra)
        )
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


def _fuzzy_reordered_withdraw_line(
    text: str, *, species_hints: Sequence[str] | None = None
) -> str:
    """Repair OCR that emits ``withdrew Pokemon Trainer`` chunk order."""
    match = re.match(r"(?i)^withdrew\s+(?P<body>.+)$", text)
    if not match:
        return text
    target = _trim_sentout_garbage(
        match.group("body"), species_hints=species_hints
    )
    target_id = _fuzzy_vocab_id(
        target,
        _load_species_vocab(),
        cutoff=0.68,
        extra=species_hints,
    )
    if not target_id:
        return text
    display = _display_name_for_id(target_id, target)
    return f"Trainer withdrew {display}!"


def _fuzzy_move_in_line(text: str, *, move_hints: Sequence[str] | None = None) -> str:
    m = re.search(r"(?i)(.+?\s+used\s+)(.+)$", text)
    if not m:
        return text
    prefix, move_raw = m.group(1), _strip_trailing_punct(m.group(2))
    vocab = _load_move_vocab()
    extra = [to_id_str(h) for h in (move_hints or []) if h]
    raw_id = _norm_token(move_raw)
    # An OCR crop can lose the leading word of a compound move while leaving a
    # different, valid move name (``Rage Powder`` -> ``Powder``).  Prefer the one
    # unique known move that extends that token when the short move itself is not
    # present in the closed live context.
    contextual_extensions = [
        hint
        for hint in extra
        if len(raw_id) >= 4
        and hint != raw_id
        and raw_id not in extra
        and hint.endswith(raw_id)
    ]
    fixed_id = (
        contextual_extensions[0]
        if len(contextual_extensions) == 1
        else _fuzzy_vocab_id(move_raw, vocab, cutoff=0.68, extra=extra)
    )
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
    # Psych Up-style messages name both a target and a source. Rewriting the whole
    # leading possessive phrase would discard the source before it can be parsed.
    if re.search(r"(?i)\bcopied\b.+?'s\s+stat\s+changes", text):
        return text
    # "It's super/not very effective …" — the subject is "It", not a species.
    if re.match(r"(?i)^it['’]?s\s+", text):
        return text
    # The possessive subject in this closed ability template is the Pokemon
    # after "power of". Do not fuzzy-rewrite the entire leading phrase.
    if re.match(r"(?i)^the\s+power\s+of\s+", text):
        return text
    # Knock Off has an attacker before the possessive item holder; the generic
    # possessive matcher would otherwise treat the entire prefix as one subject.
    if re.search(r"(?i)\bknocked\s+off\b", text):
        return text

    hint_ids = [to_id_str(s) for s in species_hints if s]
    if not hint_ids:
        return text

    def fix_subject(raw: str) -> str:
        parts = re.split(r"\s+and\s+", raw, flags=re.IGNORECASE)
        if len(parts) > 1:
            return " and ".join(fix_subject(part) for part in parts)
        name, is_opponent = _split_subject(raw)
        if not name or len(_norm_token(name)) < 3:
            return raw
        raw_id = to_id_str(name)
        contextual_forms = [
            hint for hint in hint_ids
            if raw_id
            and hint != raw_id
            and hint.startswith(raw_id)
            and raw_id not in hint_ids
        ]
        key = (
            contextual_forms[0]
            if len(contextual_forms) == 1
            else _fuzzy_vocab_id(
                name,
                frozenset(hint_ids),
                cutoff=0.65,
                extra=hint_ids,
            )
        )
        if not key:
            return raw
        fixed = _display_name_for_id(key, name)
        if is_opponent:
            return f"The opposing {fixed}"
        return fixed

    # Keep both identities in the Instruct resolution line.  The generic
    # possessive rule below otherwise treats the entire ``followed the opposing
    # Oranguru`` prefix as one subject and drops the Pokémon that acted.
    instruct_follow = re.match(
        r"(?i)(?P<target>.+?)\s+followed\s+(?P<source>.+?)['’]s\s+instructions",
        text,
    )
    if instruct_follow:
        target = fix_subject(instruct_follow.group("target"))
        source = fix_subject(instruct_follow.group("source"))
        return (
            text[: instruct_follow.start("target")]
            + target
            + " followed "
            + source
            + text[instruct_follow.end("source") :]
        )

    # Keep the possessive pronoun in "because it's paralyzed" out of the generic
    # ``<subject>'s`` matcher below; only the leading Pokémon name is the subject.
    immobilized = re.match(
        r"(?i)(?P<subject>.+?)\s+couldn'?t move because (?:it['’]?s|it is) paraly[sz]ed",
        text,
    )
    if immobilized:
        subj = immobilized.group("subject")
        fixed = fix_subject(subj)
        return text[: immobilized.start("subject")] + fixed + text[immobilized.end("subject") :]

    # Stop after the move-user boundary even when the subject is already clean.
    # Otherwise a later generic possessive match can reinterpret King's Shield
    # as ``<user> used King`` plus a possessive suffix.
    used = re.match(r"(?i)(?P<subject>.+?)\s+used\s+", text)
    if used:
        subj = used.group("subject")
        fixed = fix_subject(subj)
        if fixed != subj:
            return text[: used.start("subject")] + fixed + text[used.end("subject") :]
        return text

    for pattern in (
        r"(?i)(?P<subject>.+?)'s\s+",
        r"(?i)(?P<subject>.+?)\s+fainted",
        r"(?i)(?P<subject>.+?)\s+protected\s+itself",
        # Transform and Focus Sash subtitles put the species before a fixed
        # phrase rather than a possessive verb.  Include those forms so a
        # small OCR error (for example ``Excadrilt 0n``) is corrected using the
        # closed live roster before state resolution.
        r"(?i)(?P<subject>.+?)\s+transformed\s+into\s+",
        r"(?i)(?P<subject>.+?)\s+(?:using|on\s+using)\s+(?:its|their)\s+focus\s+sash",
        r"(?i)(?P<subject>.+?)\s+hung\s+on\s+using\s+(?:its|their)\s+focus\s+sash",
        r"(?i)(?P<subject>.+?)\s+(?:was|is)\s+(?:paralyzed|burned|poisoned|badly\s+poisoned|frozen)",
        r"(?i)(?P<subject>.+?)\s+fell\s+asleep",
        r"(?i)(?P<subject>.+?)\s+is\s+fast\s+asleep",
        r"(?i)(?P<subject>.+?)'s\s+.+\s+reacting\s+to\s+",
        r"(?i)(?P<subject>.+?)\s+(?:has\s+)?mega[\s\-]?evolved",
        r"(?i)(?P<subject>.+?)\s+(?:has\s+)?evolved\s+into\s+.+?\bmega\b",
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
    text = _fuzzy_reordered_withdraw_line(text, species_hints=species_hints)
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
    blob = (
        stats_blob.lower()
        .replace(" and ", ",")
        .replace(" ad ", ",")
        .replace("&", ",")
    )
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
    low_norm = norm.lower()
    # On the live subtitle font EasyOCR can read the leading ``f`` in ``fell``
    # as ``t`` or ``y``. This parser is already anchored to a possessive + known
    # stat, so accepting ``tell``/``yell`` does not turn ordinary prose into a
    # stat event.
    if not any(verb in low_norm for verb in ("rose", "fell", "tell", "yell")):
        return None
    # Ignore "won't go any higher/lower" no-op messages.
    if "go any higher" in norm or "go any lower" in norm or "can't go" in norm:
        return None

    def build_event(subject_blob: str, stats: list[str], amount: int) -> dict[str, Any] | None:
        raw_subjects = [
            part.strip()
            for part in re.split(r"\s+and\s+", subject_blob, flags=re.IGNORECASE)
            if part.strip()
        ]
        resolved: list[dict[str, Any]] = []
        inherited_opponent = False
        for raw_subject in raw_subjects:
            target, is_opponent = _split_subject(raw_subject)
            inherited_opponent = inherited_opponent or is_opponent
            if not target:
                continue
            resolved.append(
                {
                    "target": to_id_str(target),
                    "target_name": target,
                    "is_opponent": is_opponent or inherited_opponent,
                }
            )
        if not resolved:
            return None
        event: dict[str, Any] = {
            "type": "stat_boost",
            **resolved[0],
            "stats": stats,
            "amount": amount,
        }
        if len(resolved) > 1:
            event["targets"] = resolved
        return event

    adverbs = r"(?:sharply|harshly|drastically|severely)"
    structured = re.match(
        rf"^(?P<subject>.+?)'s\s+(?P<stats>.+?)\s+"
        rf"(?:(?P<adv_before>{adverbs})\s+)?"
        rf"(?P<verb>rose|fell|tell|yell)!?"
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
            event = build_event(structured.group("subject"), stats, sign * magnitude)
            if event:
                return event

    sign = 1 if "rose" in low_norm else -1
    magnitude = 1
    for adverb, value in _MAGNITUDE_ADVERBS.items():
        if adverb in norm:
            magnitude = value
            break

    # Remove verbs/adverbs to isolate "<subject>'s <stats>".
    head = re.sub(
        r"\b(rose|fell|tell|yell|sharply|drastically|harshly|severely)\b",
        " ",
        norm,
        flags=re.IGNORECASE,
    )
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

    return build_event(subject_blob, stats, sign * magnitude)


def _parse_belly_drum_result(norm: str) -> dict[str, Any] | None:
    """Belly Drum's result line sets Attack to its maximum stage."""
    match = re.match(
        r"(?P<subject>.+?)\s+cut\s+(?:its|their)\s+own\s+HP\s+and\s+"
        r"maximi[sz]ed\s+(?:its|their)\s+Attack",
        norm,
        re.IGNORECASE,
    )
    if not match:
        return None
    target, is_opponent = _split_subject(match.group("subject"))
    if not target:
        return None
    return {
        "type": "stat_boost",
        "target": to_id_str(target),
        "target_name": target,
        "is_opponent": is_opponent,
        "stats": ["atk"],
        "amount": 0,
        "set_to": 6,
        "source": "belly_drum",
    }


def _parse_stat_copy(norm: str) -> dict[str, Any] | None:
    """A target copies every current stat stage from another active Pokemon."""
    match = re.match(
        r"^(?P<target>.+?)\s+copied\s+(?P<source>.+?)'s\s+stat\s+changes!?$",
        norm,
        re.IGNORECASE,
    )
    if not match:
        return None
    target, is_opponent = _split_subject(match.group("target"))
    source, source_is_opponent = _split_subject(match.group("source"))
    if not target or not source:
        return None
    return {
        "type": "stat_copy",
        "target": to_id_str(target),
        "target_name": target,
        "is_opponent": is_opponent,
        "source": to_id_str(source),
        "source_name": source,
        "source_is_opponent": source_is_opponent,
    }


def _parse_faint(norm: str) -> dict[str, Any] | None:
    # Tolerate OCR garbage glued onto "fainted" (e.g. "faintedl") by not requiring
    # a trailing word boundary after the verb.
    m = re.match(r"(?P<subject>.+?)\s+fainted", norm, re.IGNORECASE)
    if not m:
        return None
    subject_blob = m.group("subject").strip()
    # Doubles can announce both simultaneous faints in one subtitle. Resolve each
    # identity independently; applying only the concatenated phrase creates an
    # unresolvable ``pelipperandgarchomp`` slot and leaves replacements stale.
    parts = [
        re.sub(r"^(?:both|all)\s+", "", part.strip(), flags=re.IGNORECASE)
        for part in re.split(r"\s+(?:and|&)\s+", subject_blob, flags=re.IGNORECASE)
        if part.strip()
    ]
    if len(parts) > 1:
        resolved: list[dict[str, Any]] = []
        inherited_opponent = False
        for part in parts:
            target, is_opponent = _split_subject(part)
            if not target:
                continue
            inherited_opponent = inherited_opponent or is_opponent
            resolved.append(
                {
                    "target": to_id_str(target),
                    "target_name": target,
                    "is_opponent": is_opponent or inherited_opponent,
                }
            )
        if not resolved:
            return None
        return {"type": "faint", **resolved[0], "targets": resolved}

    target, is_opponent = _split_subject(subject_blob)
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
    # Keep this distinct from generic recoil/damage text.  A confused mon's
    # self-hit is an interruption of its intended action and must not be treated
    # as evidence that the manually selected move executed successfully.
    confusion_self_hit = re.match(
        r"(?P<subject>.+?)\s+hurt\s+itself\s+in\s+(?:its|their)\s+confusion!?$",
        norm,
        re.IGNORECASE,
    )
    if confusion_self_hit:
        target, is_opponent = _split_subject(confusion_self_hit.group("subject"))
        if target:
            return {
                "type": "flavor",
                "kind": "confusion_self_damage",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
            }
        return {"type": "flavor", "kind": "confusion_self_damage"}
    helping_hand = re.match(
        r"(?P<user>.+?)\s+is\s+ready\s+to\s+help\s+(?P<target>.+?)!?$",
        norm,
        re.IGNORECASE,
    )
    if helping_hand:
        user, is_opponent = _split_subject(helping_hand.group("user"))
        target, target_is_opponent = _split_subject(
            _strip_trailing_punct(helping_hand.group("target"))
        )
        if user and target:
            return {
                "type": "flavor",
                "kind": "helping_hand_target",
                "user": to_id_str(user),
                "user_name": user,
                "is_opponent": is_opponent,
                "target": to_id_str(target),
                "target_name": target,
                "target_is_opponent": target_is_opponent,
            }
    wide_guard = re.match(
        r"Wide\s+Guard\s+protected\s+(?P<subject>.+?)!?$",
        norm,
        re.IGNORECASE,
    )
    if wide_guard:
        target, is_opponent = _split_subject(wide_guard.group("subject"))
        if target:
            return {
                "type": "flavor",
                "kind": "wide_guard_protected",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
            }
        return {"type": "flavor", "kind": "wide_guard_protected"}
    for pattern, kind in (
        (r"(?P<subject>.+?)\s+flinched and couldn'?t move!?$", "flinch"),
        (
            r"(?P<subject>.+?)\s+couldn'?t move because (?:it['’]?s|it is) "
            r"paraly[sz]ed!?$",
            "fully_paralyzed",
        ),
    ):
        interruption = re.match(pattern, norm, re.IGNORECASE)
        if interruption:
            target, is_opponent = _split_subject(interruption.group("subject"))
            if target:
                return {
                    "type": "flavor",
                    "kind": kind,
                    "target": to_id_str(target),
                    "target_name": target,
                    "is_opponent": is_opponent,
                }
    if re.search(
        r"(?i)\b(?:(?:super|extremely|not\s+very|mostly)\s+effective|"
        r"mostly\s+ineffective|"
        r"it['’]?s\s+effective\s+(?:on|against))\b",
        norm,
    ):
        return {"type": "flavor", "kind": "effectiveness"}
    if re.search(r"(?i)\bdoesn'?t affect\b", norm):
        return {"type": "flavor", "kind": "immunity"}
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
    if re.search(r"(?i)\bone[- ]hit\s+KO\b", norm):
        return {"type": "flavor", "kind": "one_hit_ko"}
    informational_rules = (
        (
            r"(?i)\bcheck your battle [ti]eam\b.{0,20}\b(?:then|and)\b.{0,12}\bsta(?:rt|nt)\b",
            "prebattle_instruction",
        ),
        (r"(?i)\bmust\s+recharge\b", "recharge"),
        (
            r"(?i)^(?:poisoned|burned|paraly[sz]ed|asleep|frozen)$",
            "status_ui_label",
        ),
        (r"(?i)\bbecame the center of attention\b", "redirection"),
        (r"(?i)\bis buffeted by\b", "weather_damage"),
        (r"(?i)\bhad (?:its|their) energy drained\b", "drain"),
        (r"(?i)\bflinched and couldn'?t move\b", "flinch"),
        (r"(?i)\bcouldn'?t move because (?:it['’]?s|it is) paraly[sz]ed\b", "fully_paralyzed"),
        (r"(?i)\bHP is full\b", "hp_full"),
        (r"(?i)\blost some of (?:its|their) HP\b", "hp_loss"),
        (r"(?i)\b(?:absorbed light|took its attacker down with it)\b", "battle_message"),
        (
            r"(?i)\b(?:is\s+)?overflow(?:ing|s)\s+with .+ pow(?:er)?\b",
            "battle_message",
        ),
        (r"(?i)\b(?:was not|wasn'?t) lowered\b", "stat_noop"),
        (r"(?i)\bwon'?t go any (?:higher|lower)\b", "stat_noop"),
        (r"(?i)\bis already (?:asleep|burned|poisoned|paralyzed|frozen)\b", "status_noop"),
        (r"(?i)\byour time has run out\b", "battle_time_expired"),
        # Recognized mechanics that the current stable 39x25 policy input does
        # not encode. Acknowledge them explicitly so they remain visible in the
        # battle log without being misreported as parser failures.
        (r"(?i)\bdisguise\s+was\s+busted\b", "disguise_broken"),
        (r"(?i)\bpointed stones\b", "stealth_rock"),
        (r"(?i)\b(?:was seeded|health is sapped by leech seed)\b", "leech_seed"),
        (r"(?i)\bwide guard now protects\b", "wide_guard"),
        (r"(?i)\btransformed into the .+ type\b", "terastallize"),
        (r"(?i)\bdrank down all the matcha\b", "matcha_gotcha_heal"),
        (r"(?i)\bsurrounded itself with a veil of water\b", "aqua_ring_start"),
        (r"(?i)\ba veil of water restored\b.+\bHP\b", "aqua_ring_heal"),
        (r"(?i)\b(?:is hurt by infestation|is by infestation!?\s+hurt)\b", "infestation_damage"),
        (r"(?i)\bspikes were scattered\b", "spikes"),
        (r"(?i)\bwas hurt by the spikes\b", "spikes_damage"),
        (r"(?i)\babsorbed electricity\b", "ability_effect"),
        (r"(?i)\bcan act faster than normal\b", "ability_effect"),
        (r"(?i)\btoo nervous to eat berr(?:y|ies)\b", "ability_effect"),
        (r"(?i)\bhoping to take (?:its|their) attacker down with (?:it|them)\b", "battle_message"),
        (r"(?i)\bunderwent a heroic transformation\b", "form_change"),
        # Choice-lock + Disable, or exhausted PP, produces this immediately
        # before Champions automatically substitutes Struggle.
        (r"(?i)\bhas no moves left that (?:it|they) can use\b", "no_usable_moves"),
        # This is a control-path failure, not a battle mechanic.  Keep it in the
        # deterministic stream so deploy review can distinguish a missed input
        # from Champions' normal no-usable-moves -> Struggle fallback.
        (
            r"(?i)(?:\bserver did not receive\b.{0,40}\binput\b|"
            r"\b(?:move|action) was automatically chosen\b)",
            "input_timeout",
        ),
    )
    for pattern, kind in informational_rules:
        if re.search(pattern, norm):
            return {"type": "flavor", "kind": kind}
    m = re.match(
        r"(?P<subject>.+?)\s+is about to be attacked by (?:its|their)\s+(?P<item>.+?berry)",
        norm,
        re.IGNORECASE,
    )
    if m:
        subject, is_opponent = _split_subject(m.group("subject"))
        item = _strip_trailing_punct(m.group("item"))
        if subject and item:
            return {
                "type": "flavor",
                "kind": "item_activation",
                "target": to_id_str(subject),
                "target_name": subject,
                "is_opponent": is_opponent,
                "item": to_id_str(item),
                "item_name": item,
            }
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
    if re.search(r"(?i)\b(battle has ended|won the battle|lost the battle|forfeited the battle)\b", norm):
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
        # OCR sometimes glues a noisy trainer/banner prefix directly to the fixed
        # phrase ("E+]sent out Drampa"). The phrase itself is unambiguous.
        m = re.match(r"^(?P<trainer>.*?)sent\s+out\s+(?P<mons>.+)$", norm, re.IGNORECASE)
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


def _parse_switch_out(norm: str) -> dict[str, Any] | None:
    """Pokemon leaving the field before a replacement is announced.

    Champions uses both ``Trainer withdrew Pokemon`` and ``Pokemon went back to
    Trainer``.  Capturing this transition makes a following single ``sent out``
    line unambiguous even when both HUD slots were occupied on the prior frame.
    """
    # Roar / Dragon Tail / similar phazing: Champions identifies the outgoing
    # Pokemon before announcing the randomly selected replacement.
    dragged = re.match(
        r"(?P<subject>.+?)\s+was\s+dragged\s+out!?$",
        norm,
        re.IGNORECASE,
    )
    if dragged:
        target, is_opponent = _split_subject(dragged.group("subject"))
        if target:
            return {
                "type": "switch_out",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
                "forced": True,
            }

    m = re.match(
        r"(?P<trainer>.+?)\s+withdrew\s+(?P<subject>.+?)!?$",
        norm,
        re.IGNORECASE,
    )
    if m:
        target = _strip_trailing_punct(m.group("subject"))
        if target:
            return {
                "type": "switch_out",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": True,
            }

    m = re.match(
        r"(?P<subject>.+?)\s+went\s+back\s+to\s+.+$",
        norm,
        re.IGNORECASE,
    )
    if not m:
        m = re.match(r"(?P<subject>.+?),?\s+come\s+back!?$", norm, re.IGNORECASE)
    if not m:
        return None
    target, is_opponent = _split_subject(m.group("subject"))
    if not target:
        return None
    return {
        "type": "switch_out",
        "target": to_id_str(target),
        "target_name": target,
        "is_opponent": is_opponent,
    }


def _parse_item_lost(norm: str) -> dict[str, Any] | None:
    """Held item explicitly removed or consumed."""
    m = re.match(
        r".+?\s+knocked\s+off\s+(?P<subject>.+?)'s\s+(?P<item>.+?)!?$",
        norm,
        re.IGNORECASE,
    )
    if m:
        subject = m.group("subject")
        item = _strip_trailing_punct(m.group("item"))
    else:
        consumed = re.match(
            r"(?P<subject>.+?)\s+hung\s+on\s+using\s+(?:its|their)\s+"
            r"(?P<item>Focus\s+Sash)!?$",
            norm,
            re.IGNORECASE,
        )
        if not consumed:
            # Subtitle chunks occasionally arrive reordered as
            # ``Greninja on its Focus Sash! hung using``.
            consumed = re.match(
                r"(?P<subject>.+?)\s+on\s+(?:its|their)\s+"
                r"(?P<item>Focus\s+Sash)[!l]?\s+hung\s+using!?$",
                norm,
                re.IGNORECASE,
            )
        if not consumed:
            # Another observed ordering is
            # ``Meowscarada on using its Focus Sash! hung``.
            consumed = re.match(
                r"(?P<subject>.+?)\s+on\s+using\s+(?:its|their)\s+"
                r"(?P<item>Focus\s+Sash)[!l]?\s+hung!?$",
                norm,
                re.IGNORECASE,
            )
        if not consumed:
            # Some Champions builds put ``using`` before the item and append
            # ``on`` after ``hung`` (the Dee capture).  Accept harmless OCR
            # punctuation around the fixed phrase.
            consumed = re.match(
                r"(?P<subject>.+?)\s+using\s+(?:its|their)\s+"
                r"(?P<item>Focus\s+Sash)[!l]?\s+hung(?:\s+on)?[!l]?$",
                norm,
                re.IGNORECASE,
            )
        if not consumed:
            return None
        subject = consumed.group("subject")
        item = _strip_trailing_punct(consumed.group("item"))
    target, is_opponent = _split_subject(subject)
    if not target or not item:
        return None
    return {
        "type": "item_lost",
        "target": to_id_str(target),
        "target_name": target,
        "is_opponent": is_opponent,
        "item": to_id_str(item),
        "item_name": item,
    }


def _parse_stat_restore(norm: str) -> dict[str, Any] | None:
    """White Herb restoring a named Pokemon's lowered stat stages."""
    m = re.match(
        r"(?P<subject>.+?)\s+returned\s+(?:its|their)\s+stats?\s+to\s+normal"
        r"(?:\s+using\s+(?:its|their)\s+(?P<item>White\s+Herb))?!?$",
        norm,
        re.IGNORECASE,
    )
    if not m:
        return None
    target, is_opponent = _split_subject(m.group("subject"))
    if not target:
        return None
    item = m.group("item") or ""
    return {
        "type": "stat_restore",
        "target": to_id_str(target),
        "target_name": target,
        "is_opponent": is_opponent,
        "item": to_id_str(item),
        "item_name": item,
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
    if not m:
        m = re.match(
            r"(?P<subject>.+?)\s+(?:has\s+)?evolved\s+into\s+.+?\bmega\b",
            norm,
            re.IGNORECASE,
        )
    stone: str | None = None
    if not m:
        # Champions mega-stone activation (often the only line we catch during the
        # animation): "The opposing Raichu's Raichunite Y is reacting to Logoo's Omni Ring!"
        m = re.match(
            r"(?P<subject>.+?)['’]s\s+(?P<stone>.+?)\s+(?:is\s+)?reacting\s+to\s+(?:.+?\s+)?\bomni\s*(?:ring|diag\w*)",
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
    into = re.search(r"evolved\s+into\s+(?P<form>.+)$", norm, re.IGNORECASE)
    if into:
        form = _strip_trailing_punct(into.group("form"))
        if form:
            event["form"] = form
            event["form_id"] = to_id_str(form)
    return event


def _parse_move_failure(norm: str) -> dict[str, Any] | None:
    """Parse an explicit failed/blocked move without treating it as executed.

    Showdown emits lines such as ``Farigiraf can't use Fake Out!`` when Disable,
    Taunt, Encore, or another restriction blocks a command.  The generic move
    parser only looks for ``used``/``use`` and consequently used to classify the
    subject as ``farigirafcant`` and reveal a move that never executed.
    """
    if "after the taunt" in norm.lower():
        # This line is also a Taunt-resolution signal and is handled by the
        # volatile parser below, which must retain the Taunt state.
        return None
    match = re.match(
        r"(?P<subject>.+?)\s+(?:can'?t|cannot|couldn'?t|could\s+not)\s+use\s+"
        r"(?P<move>.+?)!?$",
        norm,
        re.IGNORECASE,
    )
    if not match:
        match = re.match(
            r"(?P<subject>.+?)\s+failed\s+to\s+use\s+(?P<move>.+?)!?$",
            norm,
            re.IGNORECASE,
        )
    if not match:
        return None
    user, is_opponent = _split_subject(match.group("subject"))
    move = _strip_trailing_punct(match.group("move"))
    # Some builds append a human-readable reason ("because it is disabled", …)
    # after the move name. Keep only the named move for vocabulary/mask updates.
    move = re.split(r"\s+(?:because|as)\s+", move, maxsplit=1, flags=re.IGNORECASE)[0]
    if not user or not move:
        return None
    return {
        "type": "move_failure",
        "user": to_id_str(user),
        "user_name": user,
        "is_opponent": is_opponent,
        "move": to_id_str(move),
        "move_name": move,
    }


def _parse_transform(norm: str) -> dict[str, Any] | None:
    """Parse a battle-visible Transform without changing roster identity.

    Showdown reports this as ``Ditto transformed into Camerupt!``.  The actor
    remains Ditto for roster/faint reconciliation; the target is stored as the
    temporary battle form by the live tracker.
    """
    match = re.match(
        r"(?P<subject>.+?)\s+transformed\s+into\s+(?:the\s+)?(?P<form>.+?)!?$",
        norm,
        re.IGNORECASE,
    )
    if not match:
        return None
    user, is_opponent = _split_subject(match.group("subject"))
    form = _strip_trailing_punct(match.group("form"))
    # Tera messages use the same verb but end in ``<type> type``.  Let the
    # existing informational parser handle those instead of inventing a species.
    if not user or not form or re.search(r"\btype$", form, re.IGNORECASE):
        return None
    form_id = _fuzzy_vocab_id(form, _load_species_vocab(), cutoff=0.68)
    if not form_id:
        return None
    return {
        "type": "transform",
        "user": to_id_str(user),
        "user_name": user,
        "is_opponent": is_opponent,
        "transformed_species": form_id,
        "transformed_species_name": form,
    }


def _parse_instruct_follow(norm: str) -> dict[str, Any] | None:
    """Parse the confirmation emitted after Instruct resolves.

    The line is not a second move.  Keeping the actor and instructor explicit
    lets the live timeline explain what happened without inventing a move or
    losing the target identity during OCR cleanup.
    """
    match = re.match(
        r"(?P<target>.+?)\s+followed\s+(?P<source>.+?)['’]s\s+instructions!?$",
        norm,
        re.IGNORECASE,
    )
    if not match:
        return None
    target, target_is_opponent = _split_subject(match.group("target"))
    source, source_is_opponent = _split_subject(match.group("source"))
    if not target or not source:
        return None
    return {
        "type": "flavor",
        "kind": "instruct_followed",
        "target": to_id_str(target),
        "target_name": target,
        "source": to_id_str(source),
        "source_name": source,
        "is_opponent": target_is_opponent,
        "source_is_opponent": source_is_opponent,
    }


def _split_reordered_move(norm: str) -> tuple[str, bool, str, str] | None:
    """Recover OCR lines shaped ``Pokemon Move used``.

    A few live captures reorder the fixed ``used`` verb to the end (for example
    ``Camerupt Heat Wavel used``).  Split only where the left side is a known
    species and the right side resolves through the closed move vocabulary; a
    generic ``subject + words`` heuristic would manufacture actions from flavor
    text.
    """
    match = re.match(r"(?P<body>.+?)\s+use(?:d)?!?$", norm, re.IGNORECASE)
    if not match:
        return None
    words = match.group("body").strip().split()
    if len(words) < 2:
        return None
    species_vocab = _load_species_vocab()
    move_vocab = _load_move_vocab()
    for split in range(1, len(words)):
        subject_raw = " ".join(words[:split]).strip()
        move_raw = " ".join(words[split:]).strip()
        subject, is_opponent = _split_subject(subject_raw)
        subject_id = to_id_str(subject)
        if not subject_id or subject_id not in species_vocab:
            continue
        move_id = _fuzzy_vocab_id(move_raw, move_vocab, cutoff=0.68)
        if move_id:
            return subject, is_opponent, move_raw, move_id
    return None


def _parse_move(norm: str) -> dict[str, Any] | None:
    m = re.match(r"(?P<subject>.+?)\s+use(?:d)?\s+(?P<move>.+?)$", norm)
    reordered = None if m else _split_reordered_move(norm)
    if not m and reordered is None:
        return None
    if reordered is not None:
        user, is_opponent, move, move_id = reordered
    else:
        user, is_opponent = _split_subject(m.group("subject"))
        move = _strip_trailing_punct(m.group("move"))
        move_id = to_id_str(move)
    if not user or not move:
        return None
    move_name = move
    if to_id_str(move) != move_id:
        move_name = move_id.replace("-", " ").title()
    return {
        "type": "move",
        "user": to_id_str(user),
        "user_name": user,
        "is_opponent": is_opponent,
        "move": move_id,
        "move_name": move_name,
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
        r"(?:the\s+)?(?:snow|rain|sandstorm|hail|sunlight|sun|weather)\s+"
        r"(?:stopped|subsided|ended|faded)",
        low,
    ):
        return {"type": "weather", "weather": ""}
    for fragment, weather_id in _WEATHER_RULES:
        if fragment in low:
            return {"type": "weather", "weather": weather_id}
    return None


def _parse_terrain(norm: str) -> dict[str, Any] | None:
    low = norm.lower()
    if "weirdness disappeared from the battlefield" in low:
        return {"type": "terrain", "terrain": ""}
    if "battlefield got weird" in low:
        return {"type": "terrain", "terrain": "psychicterrain"}
    if "electric current ran across the battlefield" in low:
        return {"type": "terrain", "terrain": "electricterrain"}
    if "grass grew to cover the battlefield" in low:
        return {"type": "terrain", "terrain": "grassyterrain"}
    if "mist swirled around the battlefield" in low:
        return {"type": "terrain", "terrain": "mistyterrain"}
    for fragment, terrain_id in _TERRAIN_RULES:
        # Static Battle Info labels, move descriptions, and protection text
        # mention a terrain without starting it. Only a setting announcement
        # may refresh the turn counter.
        if re.match(
            rf"^(?:the )?{re.escape(fragment)} (?:was set|began|started|appeared|spread)(?:\b|!)",
            low,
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
    # Screens and Tailwind are encoded by the policy, so these messages are
    # state-changing rather than merely informational.  Keep the patterns
    # phrase-based to tolerate Champions' subtitle word-order/OCR variation.
    side_is_opponent = bool(re.search(r"\bopposing\b", low))
    if "tailwind" in low:
        if any(word in low for word in ("started", "blew", "blowing", "whipped up")):
            return {
                "type": "side_condition",
                "condition": "tailwind",
                "is_opponent": side_is_opponent,
                "active": True,
            }
        if any(phrase in low for phrase in ("petered out", "wore off", "stopped", "ended")):
            return {
                "type": "side_condition",
                "condition": "tailwind",
                "is_opponent": side_is_opponent,
                "active": False,
            }
    for phrase, condition in (
        ("aurora veil", "auroraveil"),
        ("light screen", "lightscreen"),
        ("reflect", "reflect"),
    ):
        if phrase not in low:
            continue
        active = not any(
            ending in low
            for ending in ("wore off", "faded", "disappeared", "ended")
        )
        if active and not any(
            start in low
            for start in ("made", "protected", "set up", "started", "stronger")
        ):
            continue
        return {
            "type": "side_condition",
            "condition": condition,
            "is_opponent": side_is_opponent,
            "active": active,
        }
    if (
        ("toxic spikes" in low or "poison spikes" in low)
        and "scattered" in low
    ):
        if re.search(r"\b(?:your|the)\s+(?:team|side)[l!]?\b", low):
            return {
                "type": "side_condition",
                "condition": "toxicspikes",
                "is_opponent": False,
                "active": True,
            }
        if "opposing" in low:
            return {
                "type": "side_condition",
                "condition": "toxicspikes",
                "is_opponent": True,
                "active": True,
            }
    rules: list[tuple[str, str, bool, bool]] = [
        (r"opposing side became cloaked in a mystical veil", "safeguard", True, True),
        (r"(?:your|the) team became cloaked in a mystical veil", "safeguard", False, True),
        (
            r"opposing side is no(?:t|w)? protected by the mystical veil.*longer",
            "safeguard",
            True,
            False,
        ),
        (
            r"(?:your|the) (?:team|side) is no(?:t|w)? protected by the mystical veil.*longer",
            "safeguard",
            False,
            False,
        ),
        (r"opposing side is protected by safeguard", "safeguard", True, True),
        (r"(?:your|the) team is protected by safeguard", "safeguard", False, True),
        (
            r"toxic spikes were scattered (?:on the ground )?(?:all )?around (?:the )?opposing",
            "toxicspikes",
            True,
            True,
        ),
        (
            r"poison spikes were scattered (?:on the ground )?(?:all )?around (?:the )?opposing",
            "toxicspikes",
            True,
            True,
        ),
        (
            r"toxic spikes were scattered (?:on the ground )?(?:all )?around (?:your|the) (?:team|side)",
            "toxicspikes",
            False,
            True,
        ),
        (
            r"poison spikes were scattered (?:on the ground )?(?:all )?around (?:your|the) (?:team|side)",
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
    confusion_clear = re.match(
        r"(?P<subject>.+?)\s+(?:(?:snapped\s+out\s+of|was\s+cured\s+of|"
        r"is\s+no\s+longer\s+in)\s+(?:its\s+)?confusion|"
        r"is\s+no\s+longer\s+confused)",
        norm,
        re.IGNORECASE,
    )
    if confusion_clear:
        target, is_opponent = _split_subject(confusion_clear.group("subject"))
        if target:
            return {
                "type": "volatile",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
                "volatile": "confusion",
                "active": False,
            }

    # Champions uses both "was burned" and "is frozen solid" phrasings; OCR may
    # also drop "solid" or misread "was" as "is".
    clear = re.match(
        r"(?P<subject>.+?)\s+(?:thawed\s+out|woke\s+up|was\s+cured|"
        r"is\s+no\s+longer\s+(?:burned|poisoned|paralyzed|frozen|asleep))",
        norm,
        re.IGNORECASE,
    )
    if clear:
        target, is_opponent = _split_subject(clear.group("subject"))
        if target:
            return {
                "type": "status",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
                "status": "",
            }

    melted = re.match(
        r"(?P<subject>.+?)'s\s+.+?\s+melted\s+the\s+ice",
        norm,
        re.IGNORECASE,
    )
    if melted:
        target, is_opponent = _split_subject(melted.group("subject"))
        if target:
            return {
                "type": "status",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
                "status": "",
                "source": "self_thaw_move",
            }

    rules = [
        (r"(?P<subject>.+?)\s+(?:was|is)\s+badly\s+poisoned", "tox"),
        (r"(?P<subject>.+?)\s+(?:was|is)\s+poisoned(?:\s+by\s+(?:the\s+)?toxic spikes)?", "psn"),
        (r"(?P<subject>.+?)\s+(?:was|is)\s+paralyzed", "par"),
        (r"(?P<subject>.+?)\s+(?:was|is|got)\s+burned", "brn"),
        (r"(?P<subject>.+?)\s+(?:was|is)\s+frozen(?:\s+solid)?", "frz"),
        (r"(?P<subject>.+?)\s+fell\s+asleep", "slp"),
        (r"(?P<subject>.+?)\s+is\s+fast\s+asleep", "slp"),
        (r"(?P<subject>.+?)\s+slept\s+and\s+restored\s+(?:its|their)\s+HP", "slp"),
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
    confusion_started = re.match(
        r"(?P<subject>.+?)\s+(?:became|is|was)\s+confused",
        norm,
        re.IGNORECASE,
    )
    if confusion_started:
        target, is_opponent = _split_subject(confusion_started.group("subject"))
        if target:
            return {
                "type": "volatile",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
                "volatile": "confusion",
                "active": True,
            }

    # Disable names the affected move when it starts, but only the Pokemon when
    # it expires. Keep the move separate so the tracker can derive the per-move
    # disabled flags consumed by the action mask.
    disabled = re.match(
        r"(?P<subject>.+?)'s\s+(?P<move>.+?)\s+was\s+disabled",
        norm,
        re.IGNORECASE,
    )
    if disabled:
        target, is_opponent = _split_subject(disabled.group("subject"))
        move = _strip_trailing_punct(disabled.group("move"))
        if target and move:
            return {
                "type": "volatile",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
                "volatile": "disable",
                "move": to_id_str(move),
                "move_name": move,
                "active": True,
            }

    disable_ended = re.match(
        r"(?P<subject>.+?)'s\s+move\s+is\s+no\s+longer\s+disabled",
        norm,
        re.IGNORECASE,
    )
    if disable_ended:
        target, is_opponent = _split_subject(disable_ended.group("subject"))
        if target:
            return {
                "type": "volatile",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
                "volatile": "disable",
                "active": False,
            }

    infestation_started = re.match(
        r"(?P<subject>.+?)\s+has\s+been\s+afflicted\s+with\s+an?\s+infestation",
        norm,
        re.IGNORECASE,
    )
    if infestation_started:
        target, is_opponent = _split_subject(infestation_started.group("subject"))
        if target:
            return {
                "type": "volatile",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
                "volatile": "infestation",
                "active": True,
            }

    infestation_ended = re.match(
        r"(?P<subject>.+?)\s+was\s+freed\s+from\s+infestation",
        norm,
        re.IGNORECASE,
    )
    if infestation_ended:
        target, is_opponent = _split_subject(infestation_ended.group("subject"))
        if target:
            return {
                "type": "volatile",
                "target": to_id_str(target),
                "target_name": target,
                "is_opponent": is_opponent,
                "volatile": "infestation",
                "active": False,
            }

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
        (r"(?P<subject>.+?)\s+ended\s+(?:its|their)\s+encore", "encore", False),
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
    mold = re.match(r"(?P<subject>.+?)\s+breaks\s+the\s+mold", norm, re.IGNORECASE)
    if mold:
        holder, is_opponent = _split_subject(mold.group("subject"))
        if holder:
            return {
                "type": "ability_item",
                "subtype": "ability",
                "holder": to_id_str(holder),
                "holder_name": holder,
                "is_opponent": is_opponent,
                "name": "Mold Breaker",
                "name_id": "moldbreaker",
            }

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

    # Champions' Fairy Aura line is frequently OCR-reordered as
    # "radiating a aural fairy" even though the on-screen ability banner is
    # unambiguous. Keep the mapping closed to this known ability.
    m_fairy_aura = re.search(
        r"(?i)(?P<subject>.+?)\s+is\s+radiating\s+(?:a\s+)?(?:fairy\s+aura|aural?\s+fairy)",
        norm,
    )
    if m_fairy_aura:
        holder, is_opponent = _split_subject(m_fairy_aura.group("subject"))
        if holder:
            return {
                "type": "ability_item",
                "subtype": "ability",
                "holder": to_id_str(holder),
                "holder_name": holder,
                "is_opponent": is_opponent,
                "name": "Fairy Aura",
                "name_id": "fairyaura",
            }

    patterns = (
        r"(?P<subject>.+?)'s\s+(?P<ability>.+?)\s+(?:boosted|raised|rose|was activated|activated)",
        r"the\s+(?P<ability>.+?)\s+(?:boosted|raised)\s+(?:the power of\s+)?(?P<subject>.+?)['']s",
        r"(?P<subject>.+?)\s+is\s+exerting\s+(?:its\s+)?(?P<ability>.+?)$",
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
    _parse_stat_copy,
    _parse_belly_drum_result,
    _parse_stat_change,
    _parse_stat_restore,
    _parse_faint,
    _parse_switch_out,
    _parse_sent_out,
    _parse_item_lost,
    _parse_mega,
    _parse_protect,
    _parse_protect_fail,
    _parse_status,
    _parse_volatile,
    _parse_move_failure,
    _parse_transform,
    _parse_instruct_follow,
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
    species_hints: Sequence[str] | None = None,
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

    # Popup crops occasionally include a one-character icon remnant before the
    # holder (``Y Ninetales's Snow Warning``).  Snap only the holder through the
    # closed species vocabulary; the ability/item half remains exact.
    raw_holder_id = to_id_str(holder)
    hint_ids = [to_id_str(item) for item in (species_hints or []) if item]
    contextual_forms = [
        hint for hint in hint_ids
        if raw_holder_id
        and hint != raw_holder_id
        and hint.startswith(raw_holder_id)
        and raw_holder_id not in hint_ids
    ]
    holder_id = (
        contextual_forms[0]
        if len(contextual_forms) == 1
        else _fuzzy_vocab_id(
            holder,
            _load_species_vocab(),
            cutoff=0.72,
            extra=species_hints,
        )
    )
    # A leading popup icon remnant (``Y Ninetales``) may prevent the contextual
    # form check above, but full-dex fuzzy matching still recovers ``ninetales``.
    # Prefer the one known regional form after that recovery.
    if holder_id:
        resolved_forms = [
            hint for hint in hint_ids
            if hint != holder_id and hint.startswith(holder_id) and holder_id not in hint_ids
        ]
        if len(resolved_forms) == 1:
            holder_id = resolved_forms[0]
    if holder_id:
        holder = _display_name_for_id(holder_id, holder)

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
    # Held-item ids are a closed alphabetic vocabulary.  A trailing OCR digit
    # (``Focus Sash 3`` -> ``focussash3``) must not be accepted as a new item:
    # doing so would overwrite the active mon's item and distort later masks.
    if subtype == "item" and re.search(r"\d", name_id):
        return None
    if subtype == "item" and (len(name.split()) > 4 or len(name_id) > 28):
        return None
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
