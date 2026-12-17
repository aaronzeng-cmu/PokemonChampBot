"""Build the public exhibition dex from the regulation export and its pinned engine."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

from config.regulation import REGULATION
from src.doubles.selfplay.common import ROOT

LANGUAGES = ('en', 'zh-Hans', 'zh-Hant', 'ja')
FIELD_MOVES = (
    'sandstorm raindance sunnyday snowscape hail grassyterrain electricterrain psychicterrain '
    'mistyterrain trickroom tailwind reflect lightscreen auroraveil safeguard wideguard quickguard struggle'
).split()
IMMUNITY_ABILITIES = {
    'levitate': 'Ground', 'flashfire': 'Fire', 'waterabsorb': 'Water', 'voltabsorb': 'Electric',
    'stormdrain': 'Water', 'lightningrod': 'Electric', 'sapsipper': 'Grass', 'eartheater': 'Ground',
    'wellbakedbody': 'Fire', 'motordrive': 'Electric', 'dryskin': 'Water',
}
FORM_NAMES = {
    'ja': {'Mega': 'メガ', 'Alola': 'アローラ', 'Galar': 'ガラル', 'Hisui': 'ヒスイ', 'Paldea': 'パルデア',
           'Eternal': 'えいえんのはな'},
    'zh-Hans': {'Mega': '超级', 'Alola': '阿罗拉', 'Galar': '伽勒尔', 'Hisui': '洗翠', 'Paldea': '帕底亚',
                'Eternal': '永恒之花'},
    'zh-Hant': {'Mega': '超級', 'Alola': '阿羅拉', 'Galar': '伽勒爾', 'Hisui': '洗翠', 'Paldea': '帕底亞',
                'Eternal': '永恆之花'},
}

ENGINE_EXPORT = """
const {Dex} = require(process.argv[1]);
const stones = {};
for (const item of Dex.items.all()) {
  if (!item.megaStone) continue;
  const targets = typeof item.megaStone === 'string'
    ? {[item.megaEvolves]: item.megaStone} : item.megaStone;
  stones[item.id] = Object.fromEntries(Object.entries(targets).map(
    ([base, mega]) => [Dex.species.get(base).id, Dex.species.get(mega).id]));
}
const types = Dex.types.all().filter(t => !t.isNonstandard && t.name !== 'Stellar');
const chart = {};
for (const attack of types) {
  chart[attack.name] = Object.fromEntries(types.map(def =>
    [def.name, [1, 2, 0.5, 0][def.damageTaken[attack.name] || 0]]));
}
console.log(JSON.stringify({stones, chart}));
"""


def showdown_id(value: str) -> str:
    return re.sub('[^a-z0-9]', '', value.lower())


def _localized_species(info, species, names, lang):
    english = info['name']
    forme = info['forme']
    base_info = species.get(info['baseSpecies'])
    if not forme or not base_info or base_info['name'] not in names:
        return names.get(english, english), english in names
    base = names[base_info['name']]
    labels = FORM_NAMES[lang]
    if forme in ('Mega', 'Mega-X', 'Mega-Y', 'Mega-Z'):
        return labels['Mega'] + base + forme[4:].lstrip('-'), True
    region = forme.partition('-')[0]
    suffix = labels.get(region) if region in ('Alola', 'Galar', 'Hisui', 'Paldea') else {
        'F': '♀', 'M': '♂', 'Eternal': labels['Eternal'],
    }.get(forme)
    return f'{base}（{suffix or forme}）', suffix is not None


class ExhibitionDex:
    def __init__(self, path: Path, engine_root: Path, pool: list[dict]):
        self.raw = json.loads(path.read_text(encoding='utf-8'))
        engine = json.loads(subprocess.check_output(
            ['node', '-e', ENGINE_EXPORT, str(engine_root)], timeout=30, encoding='utf-8',
        ))
        self.stones = engine['stones']
        self.chart = engine['chart']
        coverage = {'species': set(), 'moves': set(FIELD_MOVES), 'abilities': set(), 'items': set()}
        for team in pool:
            for index, mon in enumerate(team['mons']):
                mon.update(self.mon_fields(mon), roster_id=f'r{index}')
                coverage['species'].add(mon['species_id'])
                coverage['moves'].update(mon['move_ids'])
                if mon['item_id']:
                    coverage['items'].add(mon['item_id'])
                if mon['ability_id']:
                    coverage['abilities'].add(mon['ability_id'])
        pool_species = coverage['species'].copy()
        for holders in self.stones.values():
            for holder, mega in holders.items():
                if holder in pool_species:
                    coverage['species'].add(mega)
                    coverage['abilities'].update(self.raw['species'][mega]['abilities'])

        override_path = Path(__file__).parent / 'resources' / 'name_overrides.json'
        overrides = json.loads(override_path.read_text(encoding='utf-8'))
        self.responses = {}
        for lang in LANGUAGES:
            payload = self._payload(coverage, lang, overrides.get(lang, {}))
            body = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            self.responses[lang] = (body, '"' + hashlib.sha256(body).hexdigest() + '"')

    def _stats(self, species_id):
        entry = self.raw['species'][species_id]
        return {'species_id': species_id, 'types': entry['types'], 'base_stats': entry['baseStats']}

    def mon_fields(self, mon):
        species = showdown_id(mon['species'])
        fields = self._stats(species)
        if 'item' in mon:
            item = showdown_id(mon['item'])
            mega = self.stones.get(item, {}).get(species)
            fields.update(item_id=item, ability_id=showdown_id(mon['ability']),
                          move_ids=list(map(showdown_id, mon['moves'])), mega=self._stats(mega) if mega else None)
        return fields

    def _payload(self, coverage, lang, overrides):
        tables = {}
        if lang != 'en':
            folder = ROOT / 'src/battle_helper/resources/localization'
            path = folder / f"names_{lang.replace('-', '_')}.json"
            tables = json.loads(path.read_text(encoding='utf-8'))
            for group, names in overrides.items():
                tables[group].update(names)
        unresolved = {group: [] for group in coverage}
        payload = {
            'schema': 'exhibition-dex-v1', 'regulation': REGULATION.code, 'lang': lang,
            'types': {name: tables.get('types', {}).get(name, name) for name in self.chart},
            'type_chart': self.chart, 'immunity_abilities': IMMUNITY_ABILITIES, 'unresolved': unresolved,
        }
        for group, ids in coverage.items():
            entries = {}
            names = tables.get(group, {})
            for key in sorted(ids):
                data = self.raw[group][key]
                english = data['name'] if isinstance(data, dict) else data
                name, resolved = names.get(english, english), lang == 'en' or english in names
                if group == 'species' and lang != 'en' and english not in overrides.get(group, {}):
                    name, resolved = _localized_species(data, self.raw['species'], names, lang)
                if not resolved:
                    unresolved[group].append(key)
                entry = {'name': name, 'name_en': english}
                if group == 'species':
                    entry.update(types=data['types'], base_stats=data['baseStats'])
                elif group == 'moves':
                    entry.update({k: data[k] for k in ('type', 'category', 'accuracy', 'priority', 'pp', 'target')})
                    entry['base_power'] = data['basePower']
                entries[key] = entry
            payload[group] = entries
        return payload
