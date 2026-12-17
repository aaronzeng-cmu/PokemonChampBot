"""Normalize battle formes to roster species without importing a player runtime."""

import re

_MEGA_FORM_SUFFIXES = ("megax", "megay", "megaz", "mega")
_ETERNAL_FORM_SUFFIX = "eternal"
_GENDER_FORME_RE = re.compile(r"-[mf](?=-|$)", re.IGNORECASE)
_GENDER_FORME_BASES = frozenset({"basculegion", "indeedee", "meowstic", "oinkologne"})


def roster_species_key(species: str) -> str:
    """Map battle forme IDs to the species key used in team rosters."""
    if "," in species:
        # Showdown details were normalized before checking forme markers.
        raw = "".join(char for char in species.split(",", 1)[0] if char.isalnum()).lower()
    else:
        raw = _GENDER_FORME_RE.sub("", species)
    species_id = "".join(char for char in raw if char.isalnum()).lower()
    for suffix in _MEGA_FORM_SUFFIXES:
        if species_id.endswith(suffix) and len(species_id) > len(suffix):
            species_id = species_id.removesuffix(suffix)
            break
    if species_id.endswith(_ETERNAL_FORM_SUFFIX) and len(species_id) > len(_ETERNAL_FORM_SUFFIX):
        species_id = species_id.removesuffix(_ETERNAL_FORM_SUFFIX)
    if species_id[-1:] in "mf" and species_id[:-1] in _GENDER_FORME_BASES:
        species_id = species_id[:-1]
    return species_id
