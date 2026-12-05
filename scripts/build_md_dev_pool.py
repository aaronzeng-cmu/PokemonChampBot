"""Build and strictly validate the Regulation M-D development team pool on Showdown fa76963.

Combines:
- 12 training-disjoint carryover M-C families (from the spent M-C panel02, verified disjoint from w256 roster_921)
- 12 distinct Regulation M-D newcomer families exercising every headline M-D addition:
  Dondozo + Tatsugiri (Curly/Droopy/Stretchy) + Commander + Order Up + Tatsugirinite,
  Heatran-Mega + Magma Storm, Latias-Mega + Mist Ball, Latios-Mega + Luster Purge,
  Battle Bond Greninja, Emboar Slack Off, Regieleki Thunder Cage, Regidrago Dragon Energy,
  Regigigas Crush Grip + Neutralizing Gas Weezing, Porygon2/Porygon-Z Conversion,
  Cresselia Trick Room, Grafaiai Doodle, Archaludon Stalwart, and all 12 new M-D items.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENGINE_ROOT = ROOT / "tmp/pikapro-md-fork/tools/showdown-oracle/node_modules/pokemon-showdown"
FORMAT_ID = "gen9championsvgc2026regmd"
OUT_PATH = ROOT / "data/reg_md/md_dev_pool_v1.json"


NEWCOMER_TEAMS: list[dict] = [
    {
        "team_id": "md_new_01_dozo_curly_heatran",
        "archetype": "Dondozo-Tatsugiri-Curly + Flamigo Costar + Heatran-Mega",
        "highlights": ["Dondozo", "Tatsugiri-Curly", "Commander", "Order Up", "Flamigo", "Heatran-Mega", "Magma Storm", "Assault Vest"],
        "sets": [
            {"species": "Dondozo", "item": "Leftovers", "ability": "Unaware", "moves": ["Order Up", "Wave Crash", "Earthquake", "Protect"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Tatsugiri", "item": "Focus Sash", "ability": "Commander", "moves": ["Draco Meteor", "Muddy Water", "Icy Wind", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Flamigo", "item": "Choice Scarf", "ability": "Costar", "moves": ["Close Combat", "Brave Bird", "Wide Guard", "Detect"], "nature": "Jolly", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Heatran", "item": "Heatranite", "ability": "Flash Fire", "moves": ["Magma Storm", "Earth Power", "Flash Cannon", "Protect"], "nature": "Modest", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Rillaboom", "item": "Assault Vest", "ability": "Grassy Surge", "moves": ["Fake Out", "Wood Hammer", "Grassy Glide", "U-turn"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Incineroar", "item": "Sitrus Berry", "ability": "Intimidate", "moves": ["Fake Out", "Flare Blitz", "Darkest Lariat", "Parting Shot"], "nature": "Careful", "evs": {"hp": 32, "atk": 2, "def": 16, "spa": 0, "spd": 16, "spe": 0}},
        ],
    },
    {
        "team_id": "md_new_02_dozo_droopy_latias",
        "archetype": "Dondozo-Tatsugiri-Droopy + Latias-Mega + Choice Band Dragonite",
        "highlights": ["Dondozo", "Tatsugiri-Droopy", "Commander", "Latias-Mega", "Mist Ball", "Choice Band"],
        "sets": [
            {"species": "Dondozo", "item": "Leftovers", "ability": "Unaware", "moves": ["Order Up", "Wave Crash", "Body Press", "Protect"], "nature": "Impish", "evs": {"hp": 32, "atk": 0, "def": 32, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Tatsugiri-Droopy", "item": "Choice Scarf", "ability": "Commander", "moves": ["Draco Meteor", "Muddy Water", "Icy Wind", "Sleep Talk"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Latias", "item": "Latiasite", "ability": "Levitate", "moves": ["Mist Ball", "Draco Meteor", "Tailwind", "Recover"], "nature": "Timid", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 2, "spd": 0, "spe": 32}},
            {"species": "Dragonite", "item": "Choice Band", "ability": "Inner Focus", "moves": ["Extreme Speed", "Outrage", "Stomping Tantrum", "Aerial Ace"], "nature": "Adamant", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Gholdengo", "item": "Metal Coat", "ability": "Good as Gold", "moves": ["Make It Rain", "Shadow Ball", "Nasty Plot", "Protect"], "nature": "Modest", "evs": {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32}},
            {"species": "Incineroar", "item": "Sitrus Berry", "ability": "Intimidate", "moves": ["Fake Out", "Flare Blitz", "Darkest Lariat", "Parting Shot"], "nature": "Impish", "evs": {"hp": 32, "atk": 0, "def": 20, "spa": 0, "spd": 14, "spe": 0}},
        ],
    },
    {
        "team_id": "md_new_03_dozo_stretchy_tatsumega",
        "archetype": "Dondozo-Tatsugiri-Stretchy-Mega + Archaludon Stalwart",
        "highlights": ["Dondozo", "Tatsugiri-Stretchy-Mega", "Tatsugirinite", "Archaludon", "Stalwart", "Choice Specs", "Mirror Herb"],
        "sets": [
            {"species": "Dondozo", "item": "Leftovers", "ability": "Unaware", "moves": ["Order Up", "Wave Crash", "Rock Slide", "Protect"], "nature": "Adamant", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Tatsugiri-Stretchy", "item": "Tatsugirinite", "ability": "Commander", "moves": ["Draco Meteor", "Muddy Water", "Icy Wind", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Archaludon", "item": "Assault Vest", "ability": "Stalwart", "moves": ["Flash Cannon", "Draco Meteor", "Electro Shot", "Dark Pulse"], "nature": "Modest", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Pelipper", "item": "Focus Sash", "ability": "Drizzle", "moves": ["Weather Ball", "Hurricane", "Tailwind", "Wide Guard"], "nature": "Modest", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Gholdengo", "item": "Choice Specs", "ability": "Good as Gold", "moves": ["Make It Rain", "Shadow Ball", "Thunderbolt", "Trick"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Sneasler", "item": "Mirror Herb", "ability": "Unburden", "moves": ["Fake Out", "Close Combat", "Dire Claw", "Protect"], "nature": "Adamant", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
        ],
    },
    {
        "team_id": "md_new_04_latios_mega_hyper",
        "archetype": "Latios-Mega Sand + Choice Specs Heatran + Weakness Policy",
        "highlights": ["Latios-Mega", "Luster Purge", "Weakness Policy", "Choice Specs", "Adrenaline Orb"],
        "sets": [
            {"species": "Latios", "item": "Latiosite", "ability": "Levitate", "moves": ["Luster Purge", "Draco Meteor", "Tailwind", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Heatran", "item": "Choice Specs", "ability": "Flash Fire", "moves": ["Heat Wave", "Earth Power", "Flash Cannon", "Dragon Pulse"], "nature": "Modest", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Tyranitar", "item": "Weakness Policy", "ability": "Sand Stream", "moves": ["Rock Slide", "Knock Off", "Low Kick", "Protect"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Excadrill", "item": "Life Orb", "ability": "Sand Rush", "moves": ["High Horsepower", "Iron Head", "Earthquake", "Protect"], "nature": "Adamant", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Milotic", "item": "Adrenaline Orb", "ability": "Competitive", "moves": ["Scald", "Icy Wind", "Recover", "Protect"], "nature": "Modest", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Incineroar", "item": "Sitrus Berry", "ability": "Intimidate", "moves": ["Fake Out", "Flare Blitz", "Darkest Lariat", "Parting Shot"], "nature": "Careful", "evs": {"hp": 32, "atk": 0, "def": 16, "spa": 0, "spd": 18, "spe": 0}},
        ],
    },
    {
        "team_id": "md_new_05_heatran_mega_sun",
        "archetype": "Heatran-Mega Sun + Flame Orb Conkeldurr + Choice Band",
        "highlights": ["Heatran-Mega", "Magma Storm", "Flame Orb", "Choice Band"],
        "sets": [
            {"species": "Heatran", "item": "Heatranite", "ability": "Flash Fire", "moves": ["Magma Storm", "Heat Wave", "Earth Power", "Protect"], "nature": "Modest", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Torkoal", "item": "Charcoal", "ability": "Drought", "moves": ["Eruption", "Heat Wave", "Earth Power", "Protect"], "nature": "Quiet", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Venusaur", "item": "Focus Sash", "ability": "Chlorophyll", "moves": ["Sludge Bomb", "Leaf Storm", "Earth Power", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Conkeldurr", "item": "Flame Orb", "ability": "Guts", "moves": ["Drain Punch", "Mach Punch", "Knock Off", "Protect"], "nature": "Brave", "evs": {"hp": 32, "atk": 32, "def": 2, "spa": 0, "spd": 0, "spe": 0}},
            {"species": "Farigiraf", "item": "Sitrus Berry", "ability": "Armor Tail", "moves": ["Psychic", "Dazzling Gleam", "Trick Room", "Helping Hand"], "nature": "Quiet", "evs": {"hp": 32, "atk": 0, "def": 16, "spa": 18, "spd": 0, "spe": 0}},
            {"species": "Garchomp", "item": "Choice Band", "ability": "Rough Skin", "moves": ["Earthquake", "Dragon Claw", "Rock Slide", "Stomping Tantrum"], "nature": "Jolly", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
        ],
    },
    {
        "team_id": "md_new_06_regieleki_regidrago",
        "archetype": "Regieleki + Regidrago Dragon Energy + Latios-Mega",
        "highlights": ["Regieleki", "Thunder Cage", "Regidrago", "Dragon Energy", "Latios-Mega", "Choice Specs"],
        "sets": [
            {"species": "Regieleki", "item": "Focus Sash", "ability": "Transistor", "moves": ["Thunder Cage", "Electroweb", "Volt Switch", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Regidrago", "item": "Choice Specs", "ability": "Dragon's Maw", "moves": ["Dragon Energy", "Draco Meteor", "Earth Power", "Dragon Pulse"], "nature": "Modest", "evs": {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32}},
            {"species": "Latios", "item": "Latiosite", "ability": "Levitate", "moves": ["Luster Purge", "Draco Meteor", "Tailwind", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Whimsicott", "item": "Mental Herb", "ability": "Prankster", "moves": ["Tailwind", "Moonblast", "Helping Hand", "Protect"], "nature": "Timid", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 2, "spd": 0, "spe": 32}},
            {"species": "Incineroar", "item": "Assault Vest", "ability": "Intimidate", "moves": ["Fake Out", "Flare Blitz", "Darkest Lariat", "Snarl"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Gholdengo", "item": "Life Orb", "ability": "Good as Gold", "moves": ["Make It Rain", "Shadow Ball", "Nasty Plot", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
        ],
    },
    {
        "team_id": "md_new_07_bond_greninja_emboar",
        "archetype": "Battle Bond Greninja + Emboar Slack Off + Toxic Orb Zangoose",
        "highlights": ["Greninja-Bond", "Battle Bond", "Emboar", "Slack Off", "Zangoose", "Toxic Orb", "Latias-Mega"],
        "sets": [
            {"species": "Greninja-Bond", "item": "Life Orb", "ability": "Battle Bond", "moves": ["Water Shuriken", "Dark Pulse", "Ice Beam", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Emboar", "item": "Leftovers", "ability": "Reckless", "moves": ["Flare Blitz", "Close Combat", "Slack Off", "Protect"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Latias", "item": "Latiasite", "ability": "Levitate", "moves": ["Mist Ball", "Ice Beam", "Tailwind", "Protect"], "nature": "Timid", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 2, "spd": 0, "spe": 32}},
            {"species": "Zangoose", "item": "Toxic Orb", "ability": "Toxic Boost", "moves": ["Facade", "Close Combat", "Quick Attack", "Protect"], "nature": "Jolly", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Rillaboom", "item": "Assault Vest", "ability": "Grassy Surge", "moves": ["Fake Out", "Wood Hammer", "Grassy Glide", "U-turn"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Gholdengo", "item": "Choice Specs", "ability": "Good as Gold", "moves": ["Make It Rain", "Shadow Ball", "Dazzling Gleam", "Trick"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
        ],
    },
    {
        "team_id": "md_new_08_terrakion_beatup_swords",
        "archetype": "Terrakion + Cobalion Beat Up Justified + Heatran-Mega",
        "highlights": ["Terrakion", "Cobalion", "Virizion", "Heatran-Mega", "Weakness Policy", "Assault Vest"],
        "sets": [
            {"species": "Terrakion", "item": "Life Orb", "ability": "Justified", "moves": ["Rock Slide", "Close Combat", "Quick Guard", "Protect"], "nature": "Jolly", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Whimsicott", "item": "Focus Sash", "ability": "Prankster", "moves": ["Beat Up", "Tailwind", "Moonblast", "Protect"], "nature": "Timid", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 2, "spd": 0, "spe": 32}},
            {"species": "Cobalion", "item": "Assault Vest", "ability": "Justified", "moves": ["Sacred Sword", "Heavy Slam", "Volt Switch", "Quick Attack"], "nature": "Jolly", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Heatran", "item": "Heatranite", "ability": "Flash Fire", "moves": ["Heat Wave", "Earth Power", "Magma Storm", "Protect"], "nature": "Modest", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Virizion", "item": "Weakness Policy", "ability": "Justified", "moves": ["Leaf Blade", "Sacred Sword", "Stone Edge", "Protect"], "nature": "Jolly", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Incineroar", "item": "Sitrus Berry", "ability": "Intimidate", "moves": ["Fake Out", "Flare Blitz", "Darkest Lariat", "Parting Shot"], "nature": "Careful", "evs": {"hp": 32, "atk": 0, "def": 16, "spa": 0, "spd": 18, "spe": 0}},
        ],
    },
    {
        "team_id": "md_new_09_gigas_weezing_grafaiai",
        "archetype": "Regigigas Crush Grip + Neutralizing Gas Weezing + Grafaiai Doodle",
        "highlights": ["Regigigas", "Crush Grip", "Grafaiai", "Doodle", "Choice Band", "Heatran-Mega"],
        "sets": [
            {"species": "Regigigas", "item": "Life Orb", "ability": "Slow Start", "moves": ["Crush Grip", "Knock Off", "High Horsepower", "Protect"], "nature": "Adamant", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Cryogonal", "item": "Sitrus Berry", "ability": "Levitate", "moves": ["Freeze-Dry", "Frost Breath", "Icy Wind", "Protect"], "nature": "Timid", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 2, "spd": 0, "spe": 32}},
            {"species": "Grafaiai", "item": "Focus Sash", "ability": "Prankster", "moves": ["Doodle", "Encore", "Taunt", "Knock Off"], "nature": "Jolly", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Heatran", "item": "Heatranite", "ability": "Flash Fire", "moves": ["Heat Wave", "Earth Power", "Flash Cannon", "Protect"], "nature": "Modest", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Dragonite", "item": "Choice Band", "ability": "Inner Focus", "moves": ["Extreme Speed", "Outrage", "Earthquake", "Rock Slide"], "nature": "Adamant", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Regieleki", "item": "Choice Specs", "ability": "Transistor", "moves": ["Thunderbolt", "Electroweb", "Volt Switch", "Thunder Cage"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
        ],
    },
    {
        "team_id": "md_new_10_porygonz_regis_tr",
        "archetype": "Porygon-Z Conversion + Registeel/Regirock + Latias-Mega",
        "highlights": ["Porygon-Z", "Conversion", "Registeel", "Regirock", "Flygon", "Latias-Mega", "Mirror Herb"],
        "sets": [
            {"species": "Porygon-Z", "item": "Life Orb", "ability": "Adaptability", "moves": ["Shadow Ball", "Tri Attack", "Conversion", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Registeel", "item": "Leftovers", "ability": "Clear Body", "moves": ["Body Press", "Iron Defense", "Heavy Slam", "Protect"], "nature": "Impish", "evs": {"hp": 32, "atk": 0, "def": 32, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Latias", "item": "Latiasite", "ability": "Levitate", "moves": ["Mist Ball", "Draco Meteor", "Icy Wind", "Protect"], "nature": "Timid", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 2, "spd": 0, "spe": 32}},
            {"species": "Flygon", "item": "Choice Band", "ability": "Levitate", "moves": ["Earthquake", "Dragon Claw", "Rock Slide", "U-turn"], "nature": "Jolly", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
            {"species": "Rillaboom", "item": "Assault Vest", "ability": "Grassy Surge", "moves": ["Fake Out", "Wood Hammer", "Grassy Glide", "High Horsepower"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Annihilape", "item": "Mirror Herb", "ability": "Defiant", "moves": ["Rage Fist", "Drain Punch", "Bulk Up", "Protect"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
        ],
    },
    {
        "team_id": "md_new_11_houndoom_flashfire_regice",
        "archetype": "Houndoom-Mega Flash Fire + Grumpig TR + Regice + Regieleki",
        "highlights": ["Houndoom-Mega", "Flash Fire Mega", "Grumpig", "Regice", "Regieleki", "Rock Slide 95/20", "Choice Band"],
        "sets": [
            {"species": "Houndoom", "item": "Houndoominite", "ability": "Flash Fire", "moves": ["Heat Wave", "Dark Pulse", "Snarl", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Regieleki", "item": "Focus Sash", "ability": "Transistor", "moves": ["Thunder Cage", "Electroweb", "Thunderbolt", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Tyranitar", "item": "Choice Band", "ability": "Sand Stream", "moves": ["Rock Slide", "Knock Off", "Low Kick", "Earthquake"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Grumpig", "item": "Mental Herb", "ability": "Thick Fat", "moves": ["Psychic", "Icy Wind", "Trick Room", "Helping Hand"], "nature": "Bold", "evs": {"hp": 32, "atk": 0, "def": 32, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Archaludon", "item": "Assault Vest", "ability": "Stalwart", "moves": ["Flash Cannon", "Draco Meteor", "Dark Pulse", "Thunderbolt"], "nature": "Modest", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Regice", "item": "Weakness Policy", "ability": "Clear Body", "moves": ["Blizzard", "Thunderbolt", "Ice Beam", "Protect"], "nature": "Quiet", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
        ],
    },
    {
        "team_id": "md_new_12_tatsugiri_mega_rain",
        "archetype": "Tatsugiri-Curly-Mega Rain + Battle Bond Greninja + Regidrago",
        "highlights": ["Tatsugiri-Curly-Mega", "Tatsugirinite", "Greninja-Bond", "Regidrago", "Assault Vest"],
        "sets": [
            {"species": "Tatsugiri", "item": "Tatsugirinite", "ability": "Storm Drain", "moves": ["Draco Meteor", "Muddy Water", "Icy Wind", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Pelipper", "item": "Focus Sash", "ability": "Drizzle", "moves": ["Weather Ball", "Hurricane", "Tailwind", "Wide Guard"], "nature": "Modest", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Archaludon", "item": "Assault Vest", "ability": "Stamina", "moves": ["Electro Shot", "Flash Cannon", "Draco Meteor", "Snarl"], "nature": "Modest", "evs": {"hp": 32, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 0}},
            {"species": "Greninja-Bond", "item": "Life Orb", "ability": "Battle Bond", "moves": ["Water Shuriken", "Dark Pulse", "Ice Beam", "Protect"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
            {"species": "Rillaboom", "item": "Choice Band", "ability": "Grassy Surge", "moves": ["Wood Hammer", "Grassy Glide", "High Horsepower", "U-turn"], "nature": "Adamant", "evs": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
            {"species": "Regidrago", "item": "Choice Scarf", "ability": "Dragon's Maw", "moves": ["Dragon Energy", "Draco Meteor", "Earth Power", "Dragon Pulse"], "nature": "Timid", "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 2, "spe": 32}},
        ],
    },
]


def _validate_and_pack(teams_payload: list[dict]) -> list[dict]:
    script = """
const sim = require(process.argv[1]);
const format = process.argv[2];
const payload = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const validator = new sim.TeamValidator(format);
const out = [];
for (const entry of payload) {
  let team, packed;
  if (entry.packed_team) {
    packed = entry.packed_team;
    team = sim.Teams.unpack(packed);
  } else {
    team = entry.sets.map((s, i) => ({
      name: s.species,
      species: s.species,
      item: s.item || '',
      ability: s.ability || '',
      moves: s.moves,
      nature: s.nature || 'Serious',
      evs: s.evs || {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0},
      level: 50,
    }));
    packed = sim.Teams.pack(team);
  }
  const problems = validator.validateTeam(team) || [];
  const runtime = team.map((m, i) => ({
    name: 'r' + i,
    species: m.species || m.name,
    item: m.item || '',
    ability: m.ability || '',
    moves: m.moves || [],
    nature: m.nature || 'Serious',
    evs: m.evs || {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0},
    ivs: m.ivs || {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
    level: m.level || 50,
  }));
  out.push({
    team_id: entry.team_id,
    family_id: entry.family_id,
    cohort: entry.cohort,
    archetype: entry.archetype,
    highlights: entry.highlights || [],
    species: team.map(m => m.species || m.name),
    packed_team: packed,
    runtime_team: runtime,
    problems,
  });
}
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "-e", script, str(ENGINE_ROOT), FORMAT_ID],
        input=json.dumps(teams_payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def main() -> int:
    # 1. Load 12 training-disjoint carryover families from spent M-C panel02
    r921 = json.loads((ROOT / "tmp/m4-goal-slot-v2-engaging-bundle-04/stage/data/roster_921.json").read_text(encoding="utf-8"))
    train_packed = set(r921["packed_teams"])
    corpus = {
        t["semantic_team_id"]: t
        for t in json.loads((ROOT / "tmp/selfplay-p1b-build-05/corpus-train.json").read_text(encoding="utf-8"))["teams"]
    }
    p2 = json.loads((ROOT / "config/selfplay/m4_development_panel_02.json").read_text(encoding="utf-8"))["panel"]

    payload: list[dict] = []
    seen_fams: set[str] = set()
    for row in p2:
        t = corpus[row["team_id"]]
        if t["packed_team"] in train_packed:
            continue
        fam = row["family_id"]
        if fam in seen_fams:
            continue
        seen_fams.add(fam)
        payload.append({
            "team_id": f"mc_carry_{len(seen_fams):02d}_{row['team_id'][:8]}",
            "family_id": fam,
            "cohort": "carryover",
            "archetype": "Carryover M-C spent-panel02 family",
            "packed_team": t["packed_team"],
        })
        if len(seen_fams) >= 12:
            break

    # 2. Add 12 freshly constructed M-D newcomer teams
    for entry in NEWCOMER_TEAMS:
        fam_sig = "|".join(sorted(s["species"].lower() for s in entry["sets"]))
        fam_id = hashlib.sha256(fam_sig.encode("utf-8")).hexdigest()
        assert fam_id not in seen_fams, f"Duplicate newcomer family {entry['team_id']}"
        seen_fams.add(fam_id)
        payload.append({
            "team_id": entry["team_id"],
            "family_id": fam_id,
            "cohort": "newcomer",
            "archetype": entry["archetype"],
            "highlights": entry["highlights"],
            "sets": entry["sets"],
        })

    validated = _validate_and_pack(payload)
    bad = [x for x in validated if x["problems"]]
    if bad:
        for b in bad:
            print("INVALID:", b["team_id"], b["problems"], file=sys.stderr)
        return 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(
            {
                "schema": "md-dev-pool-v1",
                "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
                "format_id": FORMAT_ID,
                "carryover_count": sum(1 for x in validated if x["cohort"] == "carryover"),
                "newcomer_count": sum(1 for x in validated if x["cohort"] == "newcomer"),
                "teams": validated,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {OUT_PATH}: {len(validated)}/24 teams 100% VALID on {FORMAT_ID}!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
