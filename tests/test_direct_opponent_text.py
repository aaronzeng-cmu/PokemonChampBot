import json
from pathlib import Path

from src.cv_bridge.direct_battle_log import parse_direct_log_event
from src.cv_bridge.direct_opponent_text import OpponentTextField, public_species
from config.regulation import REGULATION


def _apply(field: OpponentTextField, text: str, *, player_species=()) -> None:
    event = parse_direct_log_event(text)
    field.apply(event, raw_text=text, player_species=set(player_species))


def test_public_species_strips_flavor_titles():
    assert public_species("Grimmsnarl the Sleepy")[0] == "grimmsnarl"
    assert public_species("Sneasler of the Distant Past")[0] == "sneasler"
    assert public_species("Raichu the Former Alpha")[0] == "raichu"
    assert public_species("Pelipper")[0] == "pelipper"


def test_lead_sent_out_fills_a_then_b():
    field = OpponentTextField()
    _apply(field, "Matt sent out Pelipper and Grimmsnarl the Sleepy!")
    assert field.export()["A"]["species"] == "pelipper"
    assert field.export()["B"]["species"] == "grimmsnarl"


def test_native_icon_candidate_is_retained_but_does_not_resolve_form():
    field = OpponentTextField()
    _apply(field, "Matt sent out Indeedee and Sneasler!")
    event = parse_direct_log_event("Indeedee’s\nPsychic Surge")
    field.note_native_identity_candidate(event, {
        "species_no_candidate": 876,
        "form_id_candidate": 1,
        "gender_code_candidate": 1,
        "is_shiny_candidate": False,
        "evidence_basis": "subannounceitem_inline_pokemonicon_twice_equal",
        "semantic_mapping_reviewed": False,
        "identity_authority": False,
    })
    slot = field.export()["A"]
    assert slot["species"] == "indeedee"
    assert slot["species_candidates"] == ["indeedee", "indeedeef"]
    assert slot["native_identity_candidate"]["form_id_candidate"] == 1

    conflicting = dict(slot["native_identity_candidate"])
    conflicting["form_id_candidate"] = 0
    conflicting["evidence_basis"] = "persistent_history_content_public_identity"
    field.note_native_identity_candidate(event, conflicting)
    conflict = field.export()["A"]["native_identity_candidate"]
    assert conflict["identity_conflict"] is True
    assert conflict["identity_authority"] is False


def test_withdraw_then_send_out_keeps_the_vacated_slot():
    field = OpponentTextField()
    _apply(field, "Matt sent out Pelipper and Grimmsnarl the Sleepy!")
    _apply(field, "The opposing Grimmsnarl went back to Matt!")
    _apply(field, "Matt sent out Swampert!")
    assert field.export()["A"]["species"] == "pelipper"
    assert field.export()["B"]["species"] == "swampert"


def test_single_send_out_is_unresolved_when_both_slots_are_empty():
    field = OpponentTextField()
    _apply(field, "Matt sent out Swampert!")
    assert field.export() == {}


def test_singles_one_opponent_fills_a_and_tracks_replacement():
    field = OpponentTextField(format_id=REGULATION.singles_format)
    _apply(field, "Matt sent out Dragapult!")
    assert field.export()["A"]["species"] == "dragapult"
    assert field.health()["state_complete"] is True
    _apply(field, "The opposing Dragapult went back to Matt!")
    _apply(field, "Matt sent out Garchomp!")
    assert field.export()["A"]["species"] == "garchomp"
    assert "B" not in field.export()


def test_double_faint_then_two_singles_fill_a_then_b():
    field = OpponentTextField()
    _apply(field, "Kolo sent out Charizard and Maushold!")
    _apply(field, "The opposing Maushold fainted!")
    _apply(field, "The opposing Charizard fainted!")
    _apply(field, "Kolo sent out Samurott!")
    _apply(field, "Kolo sent out Rillaboom!")
    assert field.export()["A"]["species"] == "samurott"
    assert field.export()["B"]["species"] == "rillaboom"


def test_overlapping_switch_and_faint_fill_a_then_b():
    field = OpponentTextField()
    _apply(field, "Leo sent out Rillaboom the Great and Sneasler!")
    _apply(field, "Leo withdrew Rillaboom!")
    _apply(field, "Leo sent out Incineroar!")
    _apply(field, "The opposing Sneasler fainted!")
    _apply(field, "The opposing Incineroar went back to Leo!")
    _apply(field, "Leo sent out Rillaboom the Great!")
    _apply(field, "Leo sent out Salamence!")
    _apply(field, "The opposing Salamence has Mega Evolved into Mega Salamence!")
    assert field.export()["A"]["species"] == "rillaboom"
    assert field.export()["B"]["species"] == "salamence"
    assert field.export()["B"]["mega"] is True
    _apply(field, "Leo withdrew Rillaboom!")
    _apply(field, "Leo sent out Incineroar!")
    assert field.export()["A"]["species"] == "incineroar"
    assert field.export()["B"]["species"] == "salamence"


def test_faint_then_send_out_fills_the_fainted_slot():
    field = OpponentTextField()
    _apply(field, "Matt sent out Pelipper and Swampert!")
    _apply(field, "The opposing Swampert fainted!")
    _apply(field, "Matt sent out Archaludon!")
    assert field.export()["A"]["species"] == "pelipper"
    assert field.export()["B"]["species"] == "archaludon"
    assert field.export()["B"]["fainted"] is False


def test_unprefixed_faint_ignores_shared_player_species():
    field = OpponentTextField()
    _apply(field, "Edward Greed sent out Sneasler of the Distant Past and Raichu the Former Alpha!")
    _apply(field, "Raichu fainted!", player_species={"raichu"})
    assert field.export()["B"]["species"] == "raichu"
    assert field.export()["B"]["fainted"] is False


def test_lucario_mega_z_from_stone_then_evolve_line():
    field = OpponentTextField()
    _apply(field, "SinNed sent out Lucario the Reliable Partner and Rillaboom!")
    curly = "The opposing Lucario’s Lucarionite Z is reacting to SinNed’s Omni Ring!"
    _apply(field, curly)
    slot = field.export()["A"]
    assert slot["mega"] is True
    assert slot.get("current_species") == "lucariomegaz"
    assert slot.get("item") == "lucarionitez"
    _apply(field, "The opposing Lucario has Mega Evolved into Mega Lucario!")
    slot = field.export()["A"]
    assert slot.get("current_species") == "lucariomegaz"
    assert "mega-z" in slot["label"].lower() or "megaz" in slot["label"].lower()


def test_lucario_mega_z_is_not_generic_mega():
    from src.cv_bridge.direct_opponent_text import public_species

    assert public_species("Mega Lucario Z")[0] == "lucariomegaz"
    assert public_species("Mega Lucario")[0] == "lucario"
    assert public_species("Mega Swampert")[0] == "swampertmega"
    field = OpponentTextField()
    _apply(field, "Matt sent out Pelipper and Swampert!")
    _apply(field, "The opposing Swampert has Mega Evolved into Mega Swampert!")
    slot = field.export()["B"]
    assert slot["species"] == "swampert"
    assert slot["mega"] is True
    assert slot.get("current_species") == "swampertmega"


def test_mega_gengar_keeps_its_forme_after_switching_out():
    field = OpponentTextField()
    lines = [
        "Kaizo sent out Rillaboom and Gengar!",
        "The opposing Gengar’s Gengarite is reacting to Kaizo’s Omni Ring!",
        "The opposing Gengar has Mega Evolved into Mega Gengar!",
        "The opposing Gengar used Sludge Bomb!",
        "The opposing Gengar’s Attack fell!",
        "Kaizo withdrew Gengar!",
        "Kaizo sent out Politoed the Rank Master!",
        "Kaizo withdrew Rillaboom!",
        "Kaizo sent out Gengar!",
    ]
    for line in lines:
        _apply(field, line)
    slots = field.export()
    gengar = next(row for row in slots.values() if row["species"] == "gengar")
    politoed = next(row for row in slots.values() if row["species"] == "politoed")
    assert gengar["mega"] is True
    assert gengar["current_species"] == "gengarmega"
    assert "sludgebomb" in gengar["revealed_moves"]
    assert "boosts" not in gengar
    assert politoed["mega"] is False
    _apply(field, "The battle has ended due to a forfeit.")
    assert field.export() == {}
    _apply(field, "Kaizo sent out Rillaboom and Gengar!")
    assert field.export()["B"]["species"] == "gengar"
    assert field.export()["B"]["mega"] is False
    assert "current_species" not in field.export()["B"]


def test_charizard_mega_marks_slot_without_guessing_xy():
    field = OpponentTextField()
    _apply(field, "Kolo sent out Charizard and Maushold!")
    _apply(field, "The opposing Charizard has Mega Evolved into Mega Charizard!")
    slot = field.export()["A"]
    assert slot["mega"] is True
    assert slot["species"] == "charizard"
    assert "current_species" not in slot
    field = OpponentTextField()
    _apply(field, "Matt sent out Pelipper and Grimmsnarl the Sleepy!")
    _apply(field, "The battle has ended due to a forfeit.")
    assert field.export() == {}


def test_recorded_rain_lead_switch_and_mega_sequence():
    field = OpponentTextField()
    lines = [
        "Matt sent out Pelipper and Grimmsnarl the Sleepy!",
        "The opposing Grimmsnarl went back to Matt!",
        "Matt sent out Swampert!",
        "The opposing Swampert has Mega Evolved into Mega Swampert!",
        "Matt withdrew Pelipper!",
        "Matt sent out Archaludon!",
        "The opposing Swampert fainted!",
        "Matt sent out Grimmsnarl the Sleepy!",
        "The opposing Grimmsnarl went back to Matt!",
        "Matt sent out Pelipper!",
        "The opposing Archaludon fainted!",
    ]
    for line in lines:
        _apply(field, line)
    assert field.export()["A"]["species"] == "archaludon"
    assert field.export()["A"]["fainted"] is True
    assert field.export()["B"]["species"] == "pelipper"
    assert field.export()["B"]["fainted"] is False


def test_replay_local_direct_reader_logs_have_no_slot_misses():
    import gzip
    import pytest

    logs = sorted(Path("logs/direct_reader").glob("*/battle_log.jsonl"))
    logs.extend(sorted(Path("logs/direct_reader").glob("*/battle.pcb.jsonl")))
    logs.extend(sorted(Path("logs/direct_reader").glob("*/battle.pcb.jsonl.gz")))
    if not logs:
        pytest.skip("no local direct-reader battle archives")
    missed = []
    for path in logs:
        field = OpponentTextField()
        player: set[str] = set()
        unresolved_opponent_entries: set[str] = set()
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as source:
                archive_lines = source.read().splitlines()
        else:
            archive_lines = path.read_text(encoding="utf-8").splitlines()
        for line in archive_lines:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("kind") == "health":
                field.consume_archive_record(rec, player_species=player)
                continue
            data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
            event = rec.get("event") or data.get("interpretation")
            if not isinstance(event, dict):
                continue
            text = rec.get("text") or data.get("text") or ""
            kind = event.get("type")
            if kind == "sent_out" and not event.get("is_opponent"):
                for name in event.get("species_names") or ():
                    resolved = public_species(name if isinstance(name, str) else None)
                    if resolved:
                        player.add(resolved[0])
            vacant = [
                label for label in ("A", "B")
                if field._slot_accepts_replacement(label)
            ]
            before = field.export()
            slots_before = dict(field.slots)
            field.apply(event, raw_text=text, player_species=player)
            if kind == "sent_out" and event.get("is_opponent"):
                names = event.get("species_names") or ()
                resolved_names = {
                    resolved[0]
                    for name in names
                    if isinstance(name, str) and (resolved := public_species(name)) is not None
                }
                active_species = {
                    slot.species
                    for slot in field.slots.values()
                    if slot is not None and not slot.pending_leave and not slot.fainted
                }
                unresolved_opponent_entries.update(resolved_names - active_species)
                unresolved_opponent_entries.difference_update(active_species)
                if len(names) == 1 and len(vacant) == 1:
                    incoming = public_species(names[0] if isinstance(names[0], str) else None)
                    old = slots_before.get(vacant[0])
                    reentry = (
                        old is not None
                        and incoming is not None
                        and old.species == incoming[0]
                    )
                    already_out = incoming is not None and any(
                        slot is not None
                        and slot.species == incoming[0]
                        and not slot.pending_leave
                        and not slot.fainted
                        for slot in slots_before.values()
                    )
                    if not reentry and not already_out and field.export() == before:
                        missed.append((path.parent.name, text))
                if len(names) >= 2 and set(field.export()) != {"A", "B"}:
                    missed.append((path.parent.name, text))
            if kind == "mega_evolve" and event.get("is_opponent"):
                resolved = public_species(event.get("target_name") or event.get("target"))
                if resolved is None:
                    continue
                species = resolved[0]
                if not any(
                    slot is not None and species in {slot.species, slot.current_species}
                    for slot in field.slots.values()
                ) and species not in unresolved_opponent_entries:
                    missed.append((path.parent.name, text))
    assert missed == []


def test_opponent_stat_change_and_ability_banner():
    field = OpponentTextField()
    _apply(field, "Matt sent out Pelipper and Incineroar!")
    _apply(field, "The opposing Incineroar's Attack fell!")
    _apply(field, "The opposing Incineroar's Intimidate!")
    exported = field.export()
    assert exported["B"]["boosts"]["atk"] == -1
    assert exported["B"]["ability"] == "intimidate"
    assert "boosts" not in exported["A"]


def test_unprefixed_ability_banner_binds_to_unique_opponent():
    field = OpponentTextField()
    _apply(field, "Surmon sent out Indeedee and Sneasler!")
    _apply(field, "Indeedee’s\nPsychic Surge")
    _apply(field, "Sneasler’s\nPsychic Seed")
    exported = field.export()
    assert exported["A"]["ability"] == "psychicsurge"
    assert exported["A"]["species"] == "indeedee"
    assert exported["A"]["species_candidates"] == ["indeedee", "indeedeef"]
    assert "item" not in exported["B"]
    assert exported["B"]["item_absent"] is True
    assert exported["B"]["revealed_items"] == ["psychicseed"]
    assert exported["B"]["ability"] == "unburden"
    assert exported["B"]["volatiles"] == ["unburden"]


def test_form_specific_public_evidence_resolves_indeedee_female():
    field = OpponentTextField()
    _apply(field, "Surmon sent out Indeedee and Sneasler!")
    _apply(field, "The opposing Indeedee used Follow Me!")
    slot = field.export()["A"]
    assert slot["species"] == "indeedeef"
    assert slot["label"] == "Indeedee"
    assert "species_candidates" not in slot
    assert slot["revealed_moves"] == ["followme"]


def test_follow_me_resolves_reentered_indeedee_in_its_new_slot():
    field = OpponentTextField()
    _apply(field, "リコ sent out Indeedee and Golisopod!")
    _apply(field, "リコ withdrew Indeedee!")
    _apply(field, "リコ sent out Archaludon!")
    _apply(field, "The opposing Golisopod fainted!")
    _apply(field, "リコ sent out Indeedee!")
    _apply(field, "The opposing Indeedee used Follow Me!")
    exported = field.export()
    assert exported["A"]["species"] == "archaludon"
    assert exported["B"]["species"] == "indeedeef"
    assert exported["B"]["label"] == "Indeedee"
    assert exported["B"]["revealed_moves"] == ["followme"]
    assert "species_candidates" not in exported["B"]


def test_form_specific_ability_resolves_indeedee_without_shared_ability_guessing():
    female = OpponentTextField()
    _apply(female, "Surmon sent out Indeedee and Sneasler!")
    _apply(female, "Indeedee’s\nOwn Tempo")
    assert female.export()["A"]["species"] == "indeedeef"

    male = OpponentTextField()
    _apply(male, "Surmon sent out Indeedee and Sneasler!")
    _apply(male, "Indeedee’s\nInner Focus")
    assert male.export()["A"]["species"] == "indeedee"
    assert "species_candidates" not in male.export()["A"]


def test_singles_goodra_resolves_hisuian_from_reviewed_effectiveness_and_keeps_form():
    field = OpponentTextField(format_id=REGULATION.singles_format)
    _apply(field, "leon sent out Goodra!")
    assert field.export()["A"]["species_candidates"] == ["goodra", "goodrahisui"]
    _apply(field, "Not very effective")  # move-menu label is not battle evidence
    assert field.export()["A"]["species_candidates"] == ["goodra", "goodrahisui"]
    _apply(field, "Indeedee used Expanding Force!")
    _apply(field, "It’s not very effective...")
    assert field.export()["A"]["species"] == "goodrahisui"
    assert "species_candidates" not in field.export()["A"]
    _apply(field, "The opposing Goodra used Flamethrower!")
    assert field.export()["A"]["revealed_moves"] == ["flamethrower"]
    _apply(field, "The opposing Goodra went back to leon!")
    _apply(field, "leon sent out Lucario!")
    _apply(field, "The opposing Lucario went back to leon!")
    _apply(field, "leon sent out Goodra!")
    assert field.export()["A"]["species"] == "goodrahisui"


def test_goodra_shared_ability_stays_unresolved_but_unique_ability_resolves():
    shared = OpponentTextField(format_id=REGULATION.singles_format)
    _apply(shared, "leon sent out Goodra!")
    _apply(shared, "Goodra’s\nSap Sipper")
    assert shared.export()["A"]["species_candidates"] == ["goodra", "goodrahisui"]

    hisuian = OpponentTextField(format_id=REGULATION.singles_format)
    _apply(hisuian, "leon sent out Goodra!")
    _apply(hisuian, "Goodra’s\nShell Armor")
    assert hisuian.export()["A"]["species"] == "goodrahisui"

    regular = OpponentTextField(format_id=REGULATION.singles_format)
    _apply(regular, "leon sent out Goodra!")
    _apply(regular, "Goodra’s\nHydration")
    assert regular.export()["A"]["species"] == "goodra"
    assert "species_candidates" not in regular.export()["A"]


def test_player_ability_banner_does_not_overwrite_opponent_slot():
    field = OpponentTextField()
    _apply(field, "Surmon sent out Armarouge and Sneasler!")
    _apply(field, "Milotic’s\nCompetitive", player_species={"milotic"})
    exported = field.export()
    assert "ability" not in exported["A"]
    assert "ability" not in exported["B"]


def test_capture_gap_discards_state_until_complete_leads_reestablish_it():
    field = OpponentTextField()
    _apply(field, "Matt sent out Pelipper and Grimmsnarl!")
    assert field.health()["state_complete"] is True

    field.invalidate("source_sequence_gap")
    assert field.export() == {}
    assert field.health() == {
        "capture_continuous": False,
        "field_established": False,
        "state_complete": False,
        "gap_reason": "source_sequence_gap",
        "gap_count": 1,
    }

    # With both slots unknown, one send-out cannot identify A versus B.
    _apply(field, "Matt sent out Swampert!")
    assert field.export() == {}
    assert field.health()["capture_continuous"] is False

    _apply(field, "Matt sent out Swampert and Archaludon!")
    assert field.export()["A"]["species"] == "swampert"
    assert field.export()["B"]["species"] == "archaludon"
    assert field.health()["state_complete"] is True
    assert field.health()["gap_count"] == 1


def test_pcb_archive_health_gap_uses_same_reducer_boundary():
    field = OpponentTextField()
    event = parse_direct_log_event("Matt sent out Pelipper and Grimmsnarl!")
    field.consume_archive_record({
        "kind": "observation",
        "data": {
            "text": "Matt sent out Pelipper and Grimmsnarl!",
            "interpretation": event,
        },
    })
    assert set(field.export()) == {"A", "B"}

    field.consume_archive_record({
        "kind": "health",
        "status": "gap",
        "reason": "source_overflow",
    })
    assert field.export() == {}
    assert field.health()["gap_reason"] == "source_overflow"


def test_public_item_loss_clears_current_item_but_keeps_reveal_history():
    field = OpponentTextField()
    _apply(field, "Matt sent out Pelipper and Sneasler!")
    _apply(field, "Sneasler’s\nPsychic Seed")
    slot = field.export()["B"]
    assert "item" not in slot
    assert slot["item_absent"] is True
    assert slot["revealed_items"] == ["psychicseed"]
    assert slot["ability"] == "unburden"
    assert slot["volatiles"] == ["unburden"]

    _apply(field, "The opposing Tyranitar knocked off Sneasler's Psychic Seed!")
    slot = field.export()["B"]
    assert "item" not in slot
    assert slot["item_absent"] is True
    assert slot["revealed_items"] == ["psychicseed"]
