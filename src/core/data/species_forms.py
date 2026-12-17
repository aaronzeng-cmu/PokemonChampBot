"""Public-name form ambiguity and conservative form-resolution evidence."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from poke_env.data import to_id_str

# Champions' public nameplates/subtitles omit the sex marker for both Indeedee
# formes.  The unqualified Showdown id happens to mean male, but treating public
# text as that exact forme silently gives female Indeedee the wrong stats.
_PUBLIC_FORM_ALTERNATIVES: dict[str, tuple[str, ...]] = {
    "indeedee": ("indeedee", "indeedeef"),
    # Champions' opponent HUD and send-out subtitle both say "Goodra" for the
    # original and Hisuian forms. Their typings and Speed differ materially.
    "goodra": ("goodra", "goodrahisui"),
}

# Only one-form public facts belong here. Shared evidence such as Psychic Surge,
# Synchronize, Psychic, or Trick Room must leave the form unresolved.
_FORM_BY_ABILITY: dict[tuple[str, str], str] = {
    ("indeedee", "innerfocus"): "indeedee",
    ("indeedee", "owntempo"): "indeedeef",
    ("goodra", "hydration"): "goodra",
    ("goodra", "shellarmor"): "goodrahisui",
}
_FORM_BY_MOVE: dict[tuple[str, str], str] = {
    # Live text evidence: session 20260920_184337_71678d3d sequence 5159,
    # after the same Indeedee withdrew from A and re-entered in B.  The direct
    # journal replay resolves only the canonical form; the public label remains
    # "Indeedee" and the meta provider selects female stats/spreads.
    ("indeedee", "followme"): "indeedeef",
}

# Exact in-battle effectiveness subtitle after these fixed-type moves. These
# pairs differ between Goodra's Dragon and Dragon/Steel formes in the pinned
# Champions type chart. Menu hover text alone is not used as battle evidence.
_FORM_BY_EFFECTIVENESS: dict[tuple[str, str, str], str] = {
    ("goodra", "expandingforce", "resisted"): "goodrahisui",
    ("goodra", "expandingforce", "neutral"): "goodra",
    ("goodra", "mysticalfire", "resisted"): "goodra",
    ("goodra", "mysticalfire", "neutral"): "goodrahisui",
}

# Two distinct icons in the opponent's opened Battle Info panel give a complete
# public type pair. A single icon is not used to infer the original form because
# an incomplete second icon could make a dual-type form look monotype.
_FORM_BY_PUBLIC_TYPES: dict[tuple[str, frozenset[str]], str] = {
    ("goodra", frozenset({"steel", "dragon"})): "goodrahisui",
}


def public_form_alternatives(species: object, *, dex: object = None) -> tuple[str, ...]:
    """Stable, legal forms behind an unqualified public species label.

    The reviewed pairs remain available to the direct reader without a dex.
    The helper can additionally find future forms in its active format data;
    their native numeric indices remain unknown until independently reviewed.
    """

    species_id = to_id_str(str(species or ""))
    reviewed = _PUBLIC_FORM_ALTERNATIVES.get(species_id, ())
    if dex is None:
        return reviewed
    species_entry = dex.species(species_id)
    if not isinstance(species_entry, Mapping) or species_entry.get("is_nonstandard"):
        return reviewed
    choices = [species_id]
    for name in species_entry.get("other_formes") or ():
        entry = dex.species(name)
        if not isinstance(entry, Mapping):
            continue
        if (
            entry.get("is_nonstandard") or entry.get("tier") == "Illegal"
            or entry.get("is_mega") or entry.get("is_primal")
            or entry.get("battle_only")
            or to_id_str(str(entry.get("base_species") or "")) != species_id
        ):
            continue
        choices.append(to_id_str(str(entry.get("id") or name)))
    return tuple(dict.fromkeys((*reviewed, *choices))) if len(choices) > 1 else reviewed


def public_form_base(species: object) -> str:
    """Public name shared by an exact form, if one exists."""

    species_id = to_id_str(str(species or ""))
    for public_id, alternatives in _PUBLIC_FORM_ALTERNATIVES.items():
        if species_id in alternatives:
            return public_id
    return species_id


def resolve_public_form(
    species: object,
    *,
    ability: object = "",
    moves: Iterable[object] = (),
    candidate_forms: Iterable[object] | None = None,
) -> str | None:
    """Resolve a public form only from evidence unique to one alternative."""

    species_id = to_id_str(str(species or ""))
    alternatives = (
        tuple(to_id_str(str(item or "")) for item in candidate_forms)
        if candidate_forms is not None else _PUBLIC_FORM_ALTERNATIVES.get(species_id)
    )
    if not alternatives:
        return species_id or None
    ability_id = to_id_str(str(ability or ""))
    resolved = _FORM_BY_ABILITY.get((species_id, ability_id))
    if resolved:
        return resolved
    matches = {
        form
        for move in moves
        if (form := _FORM_BY_MOVE.get((species_id, to_id_str(str(move or "")))))
    }
    return next(iter(matches)) if len(matches) == 1 else None


def resolve_public_form_from_effectiveness(
    species: object, *, move: object, effectiveness: object
) -> str | None:
    """Resolve only reviewed, form-distinguishing move/subtitle pairs."""

    species_id = to_id_str(str(species or ""))
    move_id = to_id_str(str(move or ""))
    result = str(effectiveness or "").strip().lower()
    resolved = _FORM_BY_EFFECTIVENESS.get((species_id, move_id, result))
    alternatives = _PUBLIC_FORM_ALTERNATIVES.get(species_id, ())
    return resolved if resolved in alternatives else None


def resolve_public_form_from_types(
    species: object,
    types: Iterable[object],
    *,
    candidate_forms: Iterable[object] | None = None,
    dex: object = None,
) -> str | None:
    """Resolve a reviewed form from a complete, distinct public type pair."""

    species_id = to_id_str(str(species or ""))
    type_ids = tuple(to_id_str(str(item or "")) for item in types)
    if len(type_ids) != 2 or not all(type_ids) or type_ids[0] == type_ids[1]:
        return None
    resolved = _FORM_BY_PUBLIC_TYPES.get((species_id, frozenset(type_ids)))
    if resolved in _PUBLIC_FORM_ALTERNATIVES.get(species_id, ()):
        return resolved
    if dex is None or candidate_forms is None:
        return None
    observed_types = frozenset(type_ids)
    matches = []
    for form in candidate_forms:
        entry = dex.species(form)
        if not isinstance(entry, Mapping):
            continue
        known_types = frozenset(to_id_str(str(item)) for item in entry.get("types") or ())
        if known_types == observed_types:
            matches.append(to_id_str(str(form)))
    return matches[0] if len(matches) == 1 else None
