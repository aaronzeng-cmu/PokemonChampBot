"""Comprehensive Regulation M-D Release Gate Verification Suite (BUILD_PLAN.md Step 2).

Run against any candidate Pokémon Showdown engine checkout:
  python scripts/selfplay_md_release_gate.py --candidate-engine <path_to_showdown> --out tmp/md-gate-01

Verifies:
  1. Derived M-D doubles & Singles format existence, game types, preview/bring counts, clauses.
  2. Official M-D allowlist comparison (288 Pokémon entries + 179 held items) vs Showdown Dex.
  3. Single-reason negative controls (restricted species, illegal move, item clause, stat-point cap).
  4. All 1.3.0 / M-D live mechanics fixtures on ReferenceBattle:
       - Commander across all 3 Tatsugiri forms (Curly/Droopy/Stretchy) + Order Up boosts
       - Real target resolution when an attack targets a commanding Tatsugiri slot
       - Flash Fire persisting through Mega Evolution
       - Stalwart bypassing Substitute
       - Battle Bond Greninja KO activation
       - All 4 new Mega Evolution lines (Latias, Latios, Heatran, Tatsugiri)
       - New legal learnset (Emboar with Slack Off)
       - Patched move data (Rock Slide 95%/20% flinch; 100% Screech/Steel Wing/Metal Sound/Frost Breath)
  5. Complete preview-to-terminal CTS & OTS reference traces with M-D newcomers + frozen M-C control.
  6. 921 historical M-C team revalidation + Pikapro backend support matrix.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import Regulation  # noqa: E402
from src.doubles.selfplay.common import fresh_output, showdown_engine_root  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT as PIKAPRO_FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402

DEFAULT_ROSTER_921 = ROOT / 'data/reg_mc/mc_train_roster_921.json'  # historical M-C roster, must stay legal
OFFICIAL_POKE_HTML = ROOT / 'data/reg_md/official/md_pokemon_official.html'  # Nintendo M-D Pokemon allowlist page
OFFICIAL_ITEM_HTML = ROOT / 'data/reg_md/official/md_items_official.html'  # Nintendo M-D held-item allowlist page

LEGAL_MC_SUPPORT_MONS = [
    {
        'name': 'r3', 'species': 'Incineroar', 'item': 'Sitrus Berry', 'ability': 'Intimidate',
        'moves': ['Fake Out', 'Flare Blitz', 'Parting Shot', 'Will-O-Wisp'],
        'nature': 'Careful', 'evs': {'hp': 32, 'atk': 0, 'def': 18, 'spa': 0, 'spd': 16, 'spe': 0}, 'level': 50,
    },
    {
        'name': 'r4', 'species': 'Gholdengo', 'item': 'Metal Coat', 'ability': 'Good as Gold',
        'moves': ['Make It Rain', 'Shadow Ball', 'Nasty Plot', 'Protect'],
        'nature': 'Timid', 'evs': {'hp': 2, 'atk': 0, 'def': 0, 'spa': 32, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    {
        'name': 'r5', 'species': 'Whimsicott', 'item': 'Mental Herb', 'ability': 'Prankster',
        'moves': ['Tailwind', 'Moonblast', 'Encore', 'Protect'],
        'nature': 'Timid', 'evs': {'hp': 32, 'atk': 0, 'def': 2, 'spa': 0, 'spd': 0, 'spe': 32}, 'level': 50,
    },
]

LEGAL_MD_FIXTURE_TEAM = [
    {
        'name': 'r0', 'species': 'Dondozo', 'item': 'Leftovers', 'ability': 'Unaware',
        'moves': ['Wave Crash', 'Order Up', 'Protect', 'Earthquake'],
        'nature': 'Adamant', 'evs': {'hp': 4, 'atk': 32, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 30}, 'level': 50,
    },
    {
        'name': 'r1', 'species': 'Tatsugiri', 'item': 'Focus Sash', 'ability': 'Commander',
        'moves': ['Draco Meteor', 'Muddy Water', 'Icy Wind', 'Protect'],
        'nature': 'Timid', 'evs': {'hp': 0, 'atk': 0, 'def': 2, 'spa': 32, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    {
        'name': 'r2', 'species': 'Heatran', 'item': 'Life Orb', 'ability': 'Flash Fire',
        'moves': ['Heat Wave', 'Earth Power', 'Flash Cannon', 'Protect'],
        'nature': 'Modest', 'evs': {'hp': 32, 'atk': 0, 'def': 0, 'spa': 32, 'spd': 2, 'spe': 0}, 'level': 50,
    },
    *LEGAL_MC_SUPPORT_MONS,
]

# Single-reason negative controls (one failure reason per team!)
NEG_RESTRICTED_SPECIES = [
    {
        'name': 'r0', 'species': 'Miraidon', 'item': 'Electric Seed', 'ability': 'Hadron Engine',
        'moves': ['Dragon Pulse', 'Discharge', 'Protect', 'Hyper Beam'],
        'nature': 'Timid', 'evs': {'hp': 0, 'atk': 0, 'def': 0, 'spa': 32, 'spd': 2, 'spe': 32}, 'level': 50,
    },
    *LEGAL_MD_FIXTURE_TEAM[1:],
]

NEG_ILLEGAL_MOVE = [
    {
        'name': 'r0', 'species': 'Archaludon', 'item': 'Assault Vest', 'ability': 'Stalwart',
        'moves': ['Flash Cannon', 'Draco Meteor', 'Dark Pulse', 'Body Press'],
        'nature': 'Modest', 'evs': {'hp': 32, 'atk': 0, 'def': 2, 'spa': 32, 'spd': 0, 'spe': 0}, 'level': 50,
    },
    *LEGAL_MD_FIXTURE_TEAM[1:],
]

NEG_ITEM_CLAUSE = [
    dict(LEGAL_MD_FIXTURE_TEAM[0], item='Leftovers'),
    dict(LEGAL_MD_FIXTURE_TEAM[1], item='Leftovers'),
    *LEGAL_MD_FIXTURE_TEAM[2:],
]

NEG_STAT_POINTS = [
    dict(LEGAL_MD_FIXTURE_TEAM[0], evs={'hp': 32, 'atk': 32, 'def': 10, 'spa': 0, 'spd': 0, 'spe': 0}),
    *LEGAL_MD_FIXTURE_TEAM[1:],
]

_MC_FILLER = [
    {
        'name': 'r1', 'species': 'Garchomp', 'item': 'Focus Sash', 'ability': 'Rough Skin',
        'moves': ['Earthquake', 'Dragon Claw', 'Protect', 'Swords Dance'],
        'nature': 'Jolly', 'evs': {'hp': 0, 'atk': 32, 'def': 2, 'spa': 0, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    {
        'name': 'r2', 'species': 'Sinistcha', 'item': 'Leftovers', 'ability': 'Hospitality',
        'moves': ['Matcha Gotcha', 'Shadow Ball', 'Rage Powder', 'Protect'],
        'nature': 'Calm', 'evs': {'hp': 32, 'atk': 0, 'def': 18, 'spa': 0, 'spd': 16, 'spe': 0}, 'level': 50,
    },
    *LEGAL_MC_SUPPORT_MONS,
]

FIRE_MEGA_P1 = [
    {
        'name': 'r0', 'species': 'Houndoom', 'item': 'Houndoominite', 'ability': 'Flash Fire',
        'moves': ['Flamethrower', 'Dark Pulse', 'Protect', 'Will-O-Wisp'],
        'nature': 'Timid', 'evs': {'hp': 0, 'atk': 0, 'def': 2, 'spa': 32, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    *_MC_FILLER,
]

FIRE_MEGA_P2 = [
    {
        'name': 'r0', 'species': 'Charizard', 'item': 'Life Orb', 'ability': 'Blaze',
        'moves': ['Flamethrower', 'Protect', 'Heat Wave', 'Air Slash'],
        'nature': 'Timid', 'evs': {'hp': 0, 'atk': 0, 'def': 2, 'spa': 32, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    *_MC_FILLER,
]

STALWART_P1 = [
    {
        'name': 'r0', 'species': 'Archaludon', 'item': 'Assault Vest', 'ability': 'Stalwart',
        'moves': ['Flash Cannon', 'Dragon Pulse', 'Thunderbolt', 'Dark Pulse'],
        'nature': 'Modest', 'evs': {'hp': 32, 'atk': 0, 'def': 2, 'spa': 32, 'spd': 0, 'spe': 0}, 'level': 50,
    },
    *_MC_FILLER,
]

STALWART_P2 = [
    {
        'name': 'r0', 'species': 'Whimsicott', 'item': 'Focus Sash', 'ability': 'Prankster',
        'moves': ['Substitute', 'Protect', 'Moonblast', 'Tailwind'],
        'nature': 'Timid', 'evs': {'hp': 32, 'atk': 0, 'def': 2, 'spa': 0, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    {
        'name': 'r1', 'species': 'Garchomp', 'item': 'Life Orb', 'ability': 'Rough Skin',
        'moves': ['Earthquake', 'Dragon Claw', 'Protect', 'Swords Dance'],
        'nature': 'Jolly', 'evs': {'hp': 0, 'atk': 32, 'def': 2, 'spa': 0, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    {
        'name': 'r2', 'species': 'Sinistcha', 'item': 'Leftovers', 'ability': 'Hospitality',
        'moves': ['Matcha Gotcha', 'Shadow Ball', 'Rage Powder', 'Protect'],
        'nature': 'Calm', 'evs': {'hp': 32, 'atk': 0, 'def': 18, 'spa': 0, 'spd': 16, 'spe': 0}, 'level': 50,
    },
    LEGAL_MC_SUPPORT_MONS[0],
    LEGAL_MC_SUPPORT_MONS[1],
    {
        'name': 'r5', 'species': 'Talonflame', 'item': 'Mental Herb', 'ability': 'Gale Wings',
        'moves': ['Tailwind', 'Brave Bird', 'Protect', 'Will-O-Wisp'],
        'nature': 'Jolly', 'evs': {'hp': 0, 'atk': 32, 'def': 2, 'spa': 0, 'spd': 0, 'spe': 32}, 'level': 50,
    },
]

NEW_MEGAS_AND_FEATURES_TEAM = [
    {
        'name': 'r0', 'species': 'Latias', 'item': 'Latiasite', 'ability': 'Levitate',
        'moves': ['Mist Ball', 'Dragon Pulse', 'Recover', 'Protect'],
        'nature': 'Timid', 'evs': {'hp': 32, 'atk': 0, 'def': 0, 'spa': 2, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    {
        'name': 'r1', 'species': 'Latios', 'item': 'Latiosite', 'ability': 'Levitate',
        'moves': ['Luster Purge', 'Draco Meteor', 'Tailwind', 'Protect'],
        'nature': 'Timid', 'evs': {'hp': 0, 'atk': 0, 'def': 2, 'spa': 32, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    {
        'name': 'r2', 'species': 'Heatran', 'item': 'Heatranite', 'ability': 'Flash Fire',
        'moves': ['Magma Storm', 'Earth Power', 'Flash Cannon', 'Protect'],
        'nature': 'Modest', 'evs': {'hp': 32, 'atk': 0, 'def': 0, 'spa': 32, 'spd': 2, 'spe': 0}, 'level': 50,
    },
    {
        'name': 'r3', 'species': 'Tatsugiri', 'item': 'Tatsugirinite', 'ability': 'Commander',
        'moves': ['Draco Meteor', 'Muddy Water', 'Icy Wind', 'Protect'],
        'nature': 'Timid', 'evs': {'hp': 0, 'atk': 0, 'def': 2, 'spa': 32, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    {
        'name': 'r4', 'species': 'Greninja-Bond', 'item': 'Choice Specs', 'ability': 'Battle Bond',
        'moves': ['Water Shuriken', 'Dark Pulse', 'Ice Beam', 'Hydro Pump'],
        'nature': 'Timid', 'evs': {'hp': 0, 'atk': 0, 'def': 2, 'spa': 32, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    {
        'name': 'r5', 'species': 'Emboar', 'item': 'Choice Band', 'ability': 'Reckless',
        'moves': ['Flare Blitz', 'Close Combat', 'Slack Off', 'Protect'],
        'nature': 'Adamant', 'evs': {'hp': 32, 'atk': 32, 'def': 2, 'spa': 0, 'spd': 0, 'spe': 0}, 'level': 50,
    },
]

EMBOAR_SLACK_OFF_TEAM = [
    {
        'name': 'r0', 'species': 'Emboar', 'item': 'Leftovers', 'ability': 'Blaze',
        'moves': ['Slack Off', 'Flare Blitz', 'Close Combat', 'Protect'],
        'nature': 'Adamant', 'evs': {'hp': 32, 'atk': 32, 'def': 2, 'spa': 0, 'spd': 0, 'spe': 0}, 'level': 50,
    },
    {
        'name': 'r1', 'species': 'Greninja-Bond', 'item': 'Focus Sash', 'ability': 'Battle Bond',
        'moves': ['Water Shuriken', 'Dark Pulse', 'Ice Beam', 'Protect'],
        'nature': 'Timid', 'evs': {'hp': 0, 'atk': 0, 'def': 2, 'spa': 32, 'spd': 0, 'spe': 32}, 'level': 50,
    },
    *LEGAL_MD_FIXTURE_TEAM[2:],
]

OFFICIAL_NAME_MAP = {
    'Raichu (Alolan Form)': 'Raichu-Alola',
    'Ninetales (Alolan Form)': 'Ninetales-Alola',
    'Persian (Alolan Form)': 'Persian-Alola',
    'Arcanine (Hisuian Form)': 'Arcanine-Hisui',
    'Slowbro (Galarian Form)': 'Slowbro-Galar',
    'Tauros (Paldean Form (Combat Breed))': 'Tauros-Paldea-Combat',
    'Tauros (Paldean Form (Blaze Breed))': 'Tauros-Paldea-Blaze',
    'Tauros (Paldean Form (Aqua Breed))': 'Tauros-Paldea-Aqua',
    'Typhlosion (Hisuian Form)': 'Typhlosion-Hisui',
    'Slowking (Galarian Form)': 'Slowking-Galar',
    'Rotom (Rotom)': 'Rotom',
    'Rotom (Heat Rotom)': 'Rotom-Heat',
    'Rotom (Wash Rotom)': 'Rotom-Wash',
    'Rotom (Frost Rotom)': 'Rotom-Frost',
    'Rotom (Fan Rotom)': 'Rotom-Fan',
    'Rotom (Mow Rotom)': 'Rotom-Mow',
    'Samurott (Hisuian Form)': 'Samurott-Hisui',
    'Zoroark (Hisuian Form)': 'Zoroark-Hisui',
    'Stunfisk (Galarian Form)': 'Stunfisk-Galar',
    'Greninja (Battle Bond)': 'Greninja-Bond',
    'Floette': 'Floette-Eternal',
    'Meowstic (Male)': 'Meowstic',
    'Meowstic (Female)': 'Meowstic-F',
    'Goodra (Hisuian Form)': 'Goodra-Hisui',
    'Gourgeist (Medium Variety)': 'Gourgeist',
    'Gourgeist (Small Variety)': 'Gourgeist-Small',
    'Gourgeist (Large Variety)': 'Gourgeist-Large',
    'Gourgeist (Jumbo Variety)': 'Gourgeist-Super',
    'Avalugg (Hisuian Form)': 'Avalugg-Hisui',
    'Decidueye (Hisuian Form)': 'Decidueye-Hisui',
    'Lycanroc (Midday Form)': 'Lycanroc',
    'Lycanroc (Midnight Form)': 'Lycanroc-Midnight',
    'Lycanroc (Dusk Form)': 'Lycanroc-Dusk',
    'Toxtricity (Amped Form)': 'Toxtricity',
    'Toxtricity (Low Key Form)': 'Toxtricity-Low-Key',
    'Indeedee (Male)': 'Indeedee',
    'Indeedee (Female)': 'Indeedee-F',
    'Basculegion (Male)': 'Basculegion',
    'Basculegion (Female)': 'Basculegion-F',
    'Tatsugiri (Curly Form)': 'Tatsugiri',
    'Tatsugiri (Droopy Form)': 'Tatsugiri-Droopy',
    'Tatsugiri (Stretchy Form)': 'Tatsugiri-Stretchy',
}


def _load_official_allowlists(poke_html: Path = OFFICIAL_POKE_HTML, item_html: Path = OFFICIAL_ITEM_HTML) -> dict:
    pokes, items = [], []
    if poke_html.is_file():
        m = re.search(r'const pokemons = (\[.*?\]);', poke_html.read_text(encoding='utf-8'), re.S)
        if m:
            for code, _flag, name in json.loads(m.group(1)):
                sd = OFFICIAL_NAME_MAP.get(name, name.replace('\u2019', "'"))
                if code == '0931-002':
                    sd = 'Squawkabilly-Blue'
                elif code == '0925-001':
                    sd = 'Maushold-Four'
                pokes.append({'code': code, 'official_name': name, 'showdown_name': sd})
    if item_html.is_file():
        txt = item_html.read_text(encoding='utf-8')
        for m in re.finditer(r'<p>\u30fb([^<]+)</p>', txt):
            raw = m.group(1).strip()
            items.append({'official_name': raw, 'showdown_name': raw.replace('\u2019', "'")})
    return {'pokemon': pokes, 'items': items}


NODE_PROBE_JS = r"""
const path = require("path");
const fs = require("fs");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const engineRoot = path.resolve(input.engine_root);
const Sim = require(path.join(engineRoot, "dist/sim"));
const {ReferenceBattle} = require(path.resolve(input.ref_env_js));

function formatInfo(fmtId) {
  const f = Sim.Dex.formats.get(fmtId);
  if (!f || !f.exists) return {exists: false, id: fmtId};
  const rt = Sim.Dex.formats.getRuleTable(f);
  return {
    exists: true,
    id: f.id,
    name: f.name,
    mod: f.mod,
    gameType: f.gameType,
    ruleset: f.ruleset || [],
    banlist: f.banlist || [],
    pickedTeamSize: rt.pickedTeamSize || null,
    maxTeamSize: rt.maxTeamSize || null,
    minTeamSize: rt.minTeamSize || null,
  };
}

function validate(fmtId, team) {
  try {
    const v = new Sim.TeamValidator(fmtId);
    const errs = v.validateTeam(team) || [];
    return {ok: errs.length === 0, error_count: errs.length, errors: errs};
  } catch (e) {
    return {ok: false, error_count: 1, errors: [String(e.message || e)]};
  }
}

function runPreviewToTerminal(SimMod, fmtId, teamA, teamB, infoMode, seed) {
  const env = new ReferenceBattle(SimMod, {
    format_id: fmtId,
    teams: [teamA, teamB],
    seed,
    information_mode: infoMode,
  });
  let views = env.views();
  let steps = 0, rejections = 0;
  let rewards = [0, 0];
  for (let i = 0; i < 200; i++) {
    if (views.every(v => v.request.phase === "terminal")) break;
    const choices = views.map((v, s) => {
      const req = v.request;
      if (!req.requires_action) return null;
      if (req.phase === "preview") return {decision_id: req.decision_id, order: req.preview_orders[0]};
      // Pick first non-pass damaging/normal legal pair deterministically
      const idx = (i * 7 + s * 3) % req.legal_pairs.length;
      return {decision_id: req.decision_id, codes: req.legal_pairs[idx]};
    });
    const st = env.step(choices);
    if (!st.accepted) rejections++;
    views = st.views;
    rewards = st.rewards;
    steps++;
  }
  const fullLog = env.battle.log.join("\n");
  return {
    terminal: views.every(v => v.request.phase === "terminal"),
    steps,
    turns: env.battle.turn,
    rejections,
    rewards,
    has_showteam: fullLog.includes("|showteam|"),
    log_sha256: require("crypto").createHash("sha256").update(fullLog).digest("hex").slice(0, 16),
  };
}

const out = {
  doubles_format: formatInfo(input.doubles_format),
  singles_format: formatInfo(input.singles_format),
  official_allowlist_audit: {},
  fixtures: {},
  mechanics: {},
  traces: {},
  roster_921: {total: input.roster_921_packed.length, legal: 0, illegal: 0, sample_illegal: []},
};

// Official allowlist check against candidate Champions Dex
const dex = Sim.Dex.mod(out.doubles_format.exists ? out.doubles_format.mod : "champions");
if (input.official_allowlists.pokemon.length > 0) {
  const missingP = [], matchedP = [];
  for (const row of input.official_allowlists.pokemon) {
    const sp = dex.species.get(row.showdown_name);
    if (!sp.exists || sp.isNonstandard) missingP.push(row);
    else matchedP.push(sp.name);
  }
  const missingI = [], matchedI = [];
  for (const row of input.official_allowlists.items) {
    const it = dex.items.get(row.showdown_name);
    if (!it.exists || it.isNonstandard) missingI.push(row);
    else matchedI.push(it.name);
  }
  const sdItems = dex.items.all().filter(i => i.exists && !i.isNonstandard).map(i => i.name).sort();
  const offItemSet = new Set(matchedI);
  const extraSdItems = sdItems.filter(x => !offItemSet.has(x));
  out.official_allowlist_audit = {
    official_pokemon_count: input.official_allowlists.pokemon.length,
    matched_pokemon_count: matchedP.length,
    missing_pokemon: missingP,
    official_item_count: input.official_allowlists.items.length,
    matched_item_count: matchedI.length,
    missing_items: missingI,
    extra_showdown_items: extraSdItems,
    all_official_matched: missingP.length === 0 && missingI.length === 0 && extraSdItems.length === 0,
  };
}

// Patched 1.3.0 move data checks
const rockSlide = dex.moves.get("rockslide");
out.mechanics.patched_move_data = {
  rock_slide_accuracy: rockSlide.accuracy,
  rock_slide_flinch_chance: rockSlide.secondary ? rockSlide.secondary.chance : null,
  screech_accuracy: dex.moves.get("screech").accuracy,
  steel_wing_accuracy: dex.moves.get("steelwing").accuracy,
  metal_sound_accuracy: dex.moves.get("metalsound").accuracy,
  frost_breath_accuracy: dex.moves.get("frostbreath").accuracy,
  passed: (
    rockSlide.accuracy === 95
    && rockSlide.secondary && rockSlide.secondary.chance === 20
    && dex.moves.get("screech").accuracy === 100
    && dex.moves.get("steelwing").accuracy === 100
    && dex.moves.get("metalsound").accuracy === 100
    && dex.moves.get("frostbreath").accuracy === 100
  ),
};

if (out.doubles_format.exists) {
  out.fixtures.doubles_legal_md = validate(input.doubles_format, input.legal_team);
  out.fixtures.doubles_legal_new_megas_and_bond = validate(input.doubles_format, input.new_megas_team);
  out.fixtures.doubles_legal_emboar_slackoff = validate(input.doubles_format, input.emboar_team);
  // Single-reason negative controls
  out.fixtures.neg_restricted_species = validate(input.doubles_format, input.neg_restricted);
  out.fixtures.neg_illegal_move = validate(input.doubles_format, input.neg_move);
  out.fixtures.neg_item_clause = validate(input.doubles_format, input.neg_item);
  out.fixtures.neg_stat_points = validate(input.doubles_format, input.neg_stat);

  // Revalidate all 921 M-C historical teams
  const v921 = new Sim.TeamValidator(input.doubles_format);
  for (let i = 0; i < input.roster_921_packed.length; i++) {
    const parsed = Sim.Teams.unpack(input.roster_921_packed[i]);
    const errs = v921.validateTeam(parsed) || [];
    if (errs.length === 0) out.roster_921.legal += 1;
    else {
      out.roster_921.illegal += 1;
      if (out.roster_921.sample_illegal.length < 10) out.roster_921.sample_illegal.push({index: i, errors: errs});
    }
  }

  // 1. Commander across ALL THREE Tatsugiri forms + Order Up stat boost + targeting commanding Tatsugiri!
  const formSpecs = [
    ["Tatsugiri", "atk"],
    ["Tatsugiri-Droopy", "def"],
    ["Tatsugiri-Stretchy", "spe"],
  ];
  const formResults = {};
  let allFormsOk = true;
  let targetCommandingOk = false;
  for (const [tatsuForm, expectedStat] of formSpecs) {
    try {
      const teamA = JSON.parse(JSON.stringify(input.legal_team));
      teamA[1].species = tatsuForm;
      const env = new ReferenceBattle(Sim, {
        format_id: input.doubles_format,
        teams: [teamA, input.stalwart_p1],
        seed: [11, 22, 33, 44],
        information_mode: "ots",
      });
      const v0 = env.views();
      const order = ["r0", "r1", "r2", "r3"];
      const step0 = env.step([
        {decision_id: v0[0].request.decision_id, order},
        {decision_id: v0[1].request.decision_id, order},
      ]);
      const log0 = env.battle.log.join("\n");
      const req0 = step0.views[0].request;
      const slot1Codes = [...new Set(req0.legal_pairs.map(p => p[1]))];
      const activated = log0.includes("Commander");
      const plus2 = log0.includes("|-boost|p1a: r0|atk|2");
      const passOnly = slot1Codes.length === 1 && slot1Codes[0] === 0;
      const beforeT1 = env.battle.log.length;
      // Turn 1: Dondozo uses Order Up on +1; P2 Archaludon targets commanding Tatsugiri (+2)!
      env.battle.makeChoices("move orderup +1, pass", "move thunderbolt +2, move protect");
      const turn1Log = env.battle.log.slice(beforeT1).join("\n");
      const orderUpBoosted = turn1Log.includes(`|-boost|p1a: r0|${expectedStat}|1`);
      // Targeting commanding Tatsugiri (+2) should miss/fail cleanly without damaging Tatsugiri
      const tatsuHpFull = env.battle.sides[0].active[1].hp === env.battle.sides[0].active[1].maxhp;
      const targetedTatsuSafely = tatsuHpFull && (turn1Log.includes("|-miss|p2a: r0|p1b: r1") || turn1Log.includes("|cant|") || turn1Log.includes("|-fail|") || !turn1Log.includes("|-damage|p1b: r1"));
      if (tatsuForm === "Tatsugiri") targetCommandingOk = targetedTatsuSafely;
      const ok = activated && plus2 && passOnly && orderUpBoosted && targetedTatsuSafely;
      if (!ok) allFormsOk = false;
      formResults[tatsuForm] = {
        activated, plus2, pass_only: passOnly, expected_order_up_stat: expectedStat,
        order_up_boosted: orderUpBoosted, targeted_commanding_tatsugiri_safely: targetedTatsuSafely, passed: ok,
      };
    } catch (e) {
      allFormsOk = false;
      formResults[tatsuForm] = {passed: false, error: String(e.message || e)};
    }
  }
  out.mechanics.commander_all_tatsugiri_forms = {forms: formResults, target_commanding_slot_passed: targetCommandingOk, passed: allFormsOk};

  // 2. Flash Fire persisting through Mega Evolution
  try {
    const env = new ReferenceBattle(Sim, {
      format_id: input.doubles_format,
      teams: [input.fire_mega_p1, input.fire_mega_p2],
      seed: [21, 22, 23, 24],
      information_mode: "ots",
    });
    const v0 = env.views();
    const order = ["r0", "r2", "r3", "r4"];
    env.step([{decision_id: v0[0].request.decision_id, order}, {decision_id: v0[1].request.decision_id, order}]);
    const p1 = env.battle.sides[0];
    env.battle.makeChoices("move darkpulse +2, move protect", "move flamethrower +1, move protect");
    const hadBefore = Boolean(p1.active[0].volatiles && p1.active[0].volatiles.flashfire);
    env.battle.makeChoices("move flamethrower +1 mega, move protect", "move protect, move protect");
    const isMega = p1.active[0].species.name.includes("Mega");
    const persisted = Boolean(p1.active[0].volatiles && p1.active[0].volatiles.flashfire);
    out.mechanics.flash_fire_persists_through_mega = {
      had_before: hadBefore, mega_evolved: isMega, persisted_after_mega: persisted,
      passed: hadBefore && isMega && persisted,
    };
  } catch (e) {
    out.mechanics.flash_fire_persists_through_mega = {passed: false, error: String(e.message || e)};
  }

  // 3. Stalwart bypassing Substitute
  try {
    const env = new ReferenceBattle(Sim, {
      format_id: input.doubles_format,
      teams: [input.stalwart_p1, input.stalwart_p2],
      seed: [31, 32, 33, 34],
      information_mode: "ots",
    });
    const v0 = env.views();
    const order = ["r0", "r1", "r2", "r3"];
    env.step([{decision_id: v0[0].request.decision_id, order}, {decision_id: v0[1].request.decision_id, order}]);
    // Turn 1: P2 Whimsicott sets Substitute (Prankster priority +1), P1 Archaludon uses Flash Cannon into +1!
    const p2Whim = env.battle.sides[1].active[0];
    env.battle.makeChoices("move flashcannon +1, move protect", "move substitute, move protect");
    const subLog = env.battle.log.join("\n");
    const subCreated = subLog.includes("|-start|p2a: r0|Substitute");
    const bypassed = subCreated && (!subLog.includes("|-activate|p2a: r0|move: Substitute|[damage]")) && (p2Whim.fainted || p2Whim.hp < Math.floor(p2Whim.maxhp * 0.75));
    out.mechanics.stalwart_bypasses_substitute = {
      sub_created: subCreated, target_fainted: p2Whim.fainted, target_hp: p2Whim.hp, target_maxhp: p2Whim.maxhp,
      passed: bypassed,
    };
  } catch (e) {
    out.mechanics.stalwart_bypasses_substitute = {passed: false, error: String(e.message || e)};
  }

  // 4. All 4 new Mega lines (Latias, Latios, Heatran, Tatsugiri)
  const megaChecks = {};
  let allMegasOk = true;
  for (const [slotId, expectedMega] of [["r0", "Latias-Mega"], ["r1", "Latios-Mega"], ["r2", "Heatran-Mega"], ["r3", "Tatsugiri-Curly-Mega"]]) {
    try {
      const rest = ["r0", "r1", "r2", "r3", "r4", "r5"].filter(x => x !== slotId);
      const order = [slotId, rest[0], rest[1], rest[2]];
      const env = new ReferenceBattle(Sim, {
        format_id: input.doubles_format,
        teams: [input.new_megas_team, input.stalwart_p2],
        seed: [41, 42, 43, 44],
        information_mode: "ots",
      });
      const v0 = env.views();
      env.step([
        {decision_id: v0[0].request.decision_id, order},
        {decision_id: v0[1].request.decision_id, order: ["r0", "r1", "r2", "r3"]},
      ]);
      env.battle.makeChoices("move 4 mega, move 4", "move protect, move protect");
      const spName = env.battle.sides[0].active[0].species.name;
      const ok = spName === expectedMega;
      if (!ok) allMegasOk = false;
      megaChecks[expectedMega] = {actual_species: spName, passed: ok};
    } catch (e) {
      allMegasOk = false;
      megaChecks[expectedMega] = {passed: false, error: String(e.message || e)};
    }
  }
  out.mechanics.four_new_mega_lines = {megas: megaChecks, passed: allMegasOk};

  // 5. Battle Bond Greninja KO activation + Emboar Slack Off healing
  try {
    const env = new ReferenceBattle(Sim, {
      format_id: input.doubles_format,
      teams: [input.emboar_team, input.stalwart_p2],
      seed: [51, 52, 53, 54],
      information_mode: "ots",
    });
    const v0 = env.views();
    env.step([
      {decision_id: v0[0].request.decision_id, order: ["r0", "r1", "r2", "r3"]},
      {decision_id: v0[1].request.decision_id, order: ["r0", "r1", "r2", "r3"]},
    ]);
    // Lower P2 Whimsicott to 1 HP and P1 Emboar to 50% HP via battle state for deterministic fixture check
    const p1Emb = env.battle.sides[0].active[0];
    const p2Whim = env.battle.sides[1].active[0];
    p1Emb.hp = Math.floor(p1Emb.maxhp / 2);
    p2Whim.hp = 1;
    const beforeLog = env.battle.log.length;
    env.battle.makeChoices("move slackoff, move watershuriken +1", "move protect, move protect");
    // Wait: Whimsicott used Protect; rerun without Whimsicott Protect!
    const env2 = new ReferenceBattle(Sim, {
      format_id: input.doubles_format,
      teams: [input.emboar_team, input.stalwart_p2],
      seed: [51, 52, 53, 54],
      information_mode: "ots",
    });
    const v2 = env2.views();
    env2.step([
      {decision_id: v2[0].request.decision_id, order: ["r0", "r1", "r2", "r3"]},
      {decision_id: v2[1].request.decision_id, order: ["r0", "r1", "r2", "r3"]},
    ]);
    const e1 = env2.battle.sides[0].active[0];
    const g1 = env2.battle.sides[0].active[1];
    const w2 = env2.battle.sides[1].active[0];
    e1.hp = Math.floor(e1.maxhp / 2);
    const embHpBefore = e1.hp;
    w2.hp = 1;
    env2.battle.makeChoices("move slackoff, move darkpulse +1", "move tailwind, move protect");
    const log2 = env2.battle.log.join("\n");
    const slackOffHealed = e1.hp > embHpBefore && log2.includes("|-heal|p1a: r0|");
    const bondTriggered = log2.includes("Battle Bond") && g1.boosts.atk >= 1 && g1.boosts.spa >= 1 && g1.boosts.spe >= 1;
    out.mechanics.battle_bond_and_emboar_slack_off = {
      emboar_slack_off_healed: slackOffHealed,
      battle_bond_triggered: bondTriggered,
      greninja_boosts: g1.boosts,
      passed: slackOffHealed && bondTriggered,
    };
  } catch (e) {
    out.mechanics.battle_bond_and_emboar_slack_off = {passed: false, error: String(e.message || e)};
  }

  // 6. Full CTS & OTS preview-to-terminal reference traces with M-D newcomers!
  out.traces.md_cts = runPreviewToTerminal(Sim, input.doubles_format, input.legal_team, input.new_megas_team, "cts", [101, 102, 103, 104]);
  out.traces.md_ots = runPreviewToTerminal(Sim, input.doubles_format, input.legal_team, input.new_megas_team, "ots", [101, 102, 103, 104]);
}

if (out.singles_format.exists) {
  out.fixtures.singles_legal_md = validate(input.singles_format, input.legal_team);
  out.fixtures.singles_legal_new_megas = validate(input.singles_format, input.new_megas_team);
  out.fixtures.singles_neg_restricted = validate(input.singles_format, input.neg_restricted);
  out.fixtures.singles_neg_move = validate(input.singles_format, input.neg_move);
}

// Frozen M-C replay control
if (input.frozen_mc_engine) {
  try {
    const SimMC = require(path.join(path.resolve(input.frozen_mc_engine), "dist/sim"));
    const mcTeams = input.roster_921_packed.slice(0, 2).map(t => SimMC.Teams.unpack(t));
    out.traces.frozen_mc_control_ots = runPreviewToTerminal(SimMC, "gen9championsvgc2026regmc", mcTeams[0], mcTeams[1], "ots", [201, 202, 203, 204]);
  } catch (e) {
    out.traces.frozen_mc_control_ots = {terminal: false, error: String(e.message || e)};
  }
}

out.candidate_dex_summary = {
  mod: dex.currentMod || "champions",
  standard_species_count: dex.species.all().filter(s => s.exists && !s.isNonstandard).length,
  standard_item_count: dex.items.all().filter(i => i.exists && !i.isNonstandard).length,
};

process.stdout.write(JSON.stringify(out));
"""


def _probe_pikapro_md() -> dict:
    pk = load_pikapro()
    lines = []
    for m in LEGAL_MD_FIXTURE_TEAM:
        ev_str = ' / '.join(f'{v} {k.upper()}' for k, v in m['evs'].items() if v)
        lines.append(f"{m['species']} @ {m['item']}")
        lines.append(f"Ability: {m['ability']}")
        lines.append(f"Level: {m['level']}")
        if ev_str:
            lines.append(f"EVs: {ev_str}")
        lines.append(f"{m['nature']} Nature")
        for mv in m['moves']:
            lines.append(f"- {mv}")
        lines.append('')
    team_str = '\n'.join(lines)
    channel_md_ok = False
    channel_err = None
    try:
        from pikapro.rl import ChannelSession
        ChannelSession('gen9championsvgc2026regmd', masks='joint')
        channel_md_ok = True
    except Exception as e:
        channel_err = str(e)
    try:
        errs = pk.validate(team_str, PIKAPRO_FORMAT)
        return {
            'pikapro_version': getattr(pk, '__version__', 'unknown'),
            'preset': PIKAPRO_FORMAT,
            'md_channel_accepted': channel_md_ok,
            'md_channel_error': channel_err,
            'md_newcomers_accepted': len(errs) == 0,
            'errors': list(errs),
        }
    except Exception as e:
        return {
            'pikapro_version': getattr(pk, '__version__', 'unknown'),
            'preset': PIKAPRO_FORMAT,
            'md_channel_accepted': channel_md_ok,
            'md_channel_error': channel_err,
            'md_newcomers_accepted': False,
            'errors': [str(e)],
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate-engine', type=Path, default=None,
                   help='Showdown checkout to gate (default: pinned engine from data/<reg>/showdown_*_manifest.json)')
    p.add_argument('--target-reg', default='MD')
    p.add_argument('--mc-engine', type=Path, default=None,
                   help='Optional frozen M-C (aa6d5f0) Showdown checkout for the cross-regulation control')
    p.add_argument('--roster', type=Path, default=DEFAULT_ROSTER_921,
                   help='Packed historical teams that must stay legal under the candidate')
    p.add_argument('--official-pokemon-html', type=Path, default=OFFICIAL_POKE_HTML)
    p.add_argument('--official-items-html', type=Path, default=OFFICIAL_ITEM_HTML)
    p.add_argument('--out', type=Path, required=True, help='New output directory (must not exist)')
    args = p.parse_args()
    if args.candidate_engine is None:
        args.candidate_engine = showdown_engine_root()

    out = fresh_output(args.out)
    out.mkdir(parents=True)

    reg = Regulation(code=args.target_reg)
    roster_packed = json.loads(args.roster.read_text(encoding='utf-8'))['packed_teams']
    allowlists = _load_official_allowlists(args.official_pokemon_html, args.official_items_html)

    payload = {
        'engine_root': str(args.candidate_engine.resolve()),
        'frozen_mc_engine': str(args.mc_engine.resolve()) if args.mc_engine and args.mc_engine.exists() else None,
        'ref_env_js': str((ROOT / 'scripts/selfplay_reference_env.js').resolve()),
        'doubles_format': reg.doubles_format,
        'singles_format': reg.singles_format,
        'official_allowlists': allowlists,
        'legal_team': LEGAL_MD_FIXTURE_TEAM,
        'new_megas_team': NEW_MEGAS_AND_FEATURES_TEAM,
        'emboar_team': EMBOAR_SLACK_OFF_TEAM,
        'neg_restricted': NEG_RESTRICTED_SPECIES,
        'neg_move': NEG_ILLEGAL_MOVE,
        'neg_item': NEG_ITEM_CLAUSE,
        'neg_stat': NEG_STAT_POINTS,
        'fire_mega_p1': FIRE_MEGA_P1,
        'fire_mega_p2': FIRE_MEGA_P2,
        'stalwart_p1': STALWART_P1,
        'stalwart_p2': STALWART_P2,
        'roster_921_packed': roster_packed,
    }
    proc = subprocess.run(
        ['node', '-e', NODE_PROBE_JS],
        input=json.dumps(payload),
        text=True, capture_output=True, check=True,
    )
    sd = json.loads(proc.stdout)
    pk_probe = _probe_pikapro_md()

    fx = sd['fixtures']
    mc = sd['mechanics']
    tr = sd['traces']
    allow = sd.get('official_allowlist_audit', {})

    neg_single_reason_ok = (
        fx.get('neg_restricted_species', {}).get('ok') is False
        and fx.get('neg_restricted_species', {}).get('error_count') == 1
        and fx.get('neg_illegal_move', {}).get('ok') is False
        and fx.get('neg_illegal_move', {}).get('error_count') == 1
        and fx.get('neg_item_clause', {}).get('ok') is False
        and fx.get('neg_item_clause', {}).get('error_count') <= 2  # Showdown prints clause + detail line
        and fx.get('neg_stat_points', {}).get('ok') is False
        and fx.get('neg_stat_points', {}).get('error_count') == 1
    )

    mc_control_supplied = bool(args.mc_engine and args.mc_engine.exists())
    historical_mc_control_ok = (
        tr.get('frozen_mc_control_ots', {}).get('terminal') is True
        if mc_control_supplied
        else None
    )

    doubles_current_ok = (
        sd['doubles_format'].get('exists') is True
        and sd['doubles_format'].get('gameType') == 'doubles'
        and sd['doubles_format'].get('pickedTeamSize') == 4
        and allow.get('all_official_matched', False) is True
        and fx.get('doubles_legal_md', {}).get('ok') is True
        and fx.get('doubles_legal_new_megas_and_bond', {}).get('ok') is True
        and fx.get('doubles_legal_emboar_slackoff', {}).get('ok') is True
        and neg_single_reason_ok
        and mc.get('patched_move_data', {}).get('passed') is True
        and mc.get('commander_all_tatsugiri_forms', {}).get('passed') is True
        and mc.get('flash_fire_persists_through_mega', {}).get('passed') is True
        and mc.get('stalwart_bypasses_substitute', {}).get('passed') is True
        and mc.get('four_new_mega_lines', {}).get('passed') is True
        and mc.get('battle_bond_and_emboar_slack_off', {}).get('passed') is True
        and tr.get('md_cts', {}).get('terminal') is True
        and tr.get('md_cts', {}).get('has_showteam') is False
        and tr.get('md_ots', {}).get('terminal') is True
        and tr.get('md_ots', {}).get('has_showteam') is True
    )
    doubles_ref_ok = doubles_current_ok and (historical_mc_control_ok is not False)
    singles_ref_ok = (
        sd['singles_format'].get('exists') is True
        and sd['singles_format'].get('gameType') == 'singles'
        and sd['singles_format'].get('pickedTeamSize') == 3
        and fx.get('singles_legal_md', {}).get('ok') is True
        and fx.get('singles_legal_new_megas', {}).get('ok') is True
        and fx.get('singles_neg_restricted', {}).get('ok') is False
        and fx.get('singles_neg_move', {}).get('ok') is False
    )

    report = {
        'schema': 'md-release-gate-verification-v2',
        'target_regulation': reg.code,
        'candidate_engine': str(args.candidate_engine.resolve()),
        'derived_formats': {'doubles': reg.doubles_format, 'singles': reg.singles_format},
        'showdown': sd,
        'pikapro': pk_probe,
        'backend_support_matrix': {
            'showdown_reference_doubles': doubles_current_ok,
            'showdown_reference_doubles_with_historical_mc': doubles_ref_ok if mc_control_supplied else None,
            'historical_mc_control_supplied': mc_control_supplied,
            'historical_mc_control_ok': historical_mc_control_ok,
            'showdown_reference_singles': singles_ref_ok,
            'pikapro_policy_channel': bool(pk_probe['md_channel_accepted']),
            'pikapro_fast_trainer': bool(pk_probe['md_channel_accepted'] and pk_probe['md_newcomers_accepted']),
        },
        'neg_single_reason_ok': neg_single_reason_ok,
        'ready_to_promote_reference_pin': doubles_ref_ok and singles_ref_ok,
        'ready_for_neural_zero_shot_eval': doubles_ref_ok and bool(pk_probe['md_channel_accepted']),
        'ready_for_accelerated_md_training': doubles_ref_ok and bool(pk_probe['md_channel_accepted'] and pk_probe['md_newcomers_accepted']),
    }
    write_json(out / 'report.json', report)
    mc_tag = str(historical_mc_control_ok) if mc_control_supplied else 'skipped(no_mc_engine)'
    print(
        f'REG {reg.code} RELEASE GATE V2 | '
        f'ref_doubles={doubles_current_ok} ref_singles={singles_ref_ok} hist_mc={mc_tag} '
        f'allowlist={allow.get("all_official_matched")} ({allow.get("matched_pokemon_count")}/{allow.get("official_pokemon_count")} pokes, '
        f'{allow.get("matched_item_count")}/{allow.get("official_item_count")} items) | '
        f'pikapro_channel={pk_probe["md_channel_accepted"]} pikapro_sim={pk_probe["md_newcomers_accepted"]} -> {out / "report.json"}',
        flush=True,
    )


if __name__ == '__main__':
    main()
