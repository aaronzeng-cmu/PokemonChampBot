'use strict';
/*
 * Dump the damage/speed-relevant slice of the pinned Pokemon Showdown
 * Champions mod dex to a single JSON bundle.
 *
 * The bundle is a *cache*, not a source of truth: the engine worker in
 * engine_worker.js runs the same pinned checkout, so Python-side data and
 * engine-side data always come from one commit. `provenance.showdown_commit`
 * records which one.
 *
 * Usage:
 *   node tools/champions_engine/dump_champions_dex.js \
 *     --showdown C:/Projects/Fun/pokemon-showdown \
 *     --format gen9championsvgc2026regmc \
 *     --out data/battle_helper/champions_dex.json
 */

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const {execFileSync} = require('child_process');

const SCHEMA_VERSION = 1;

function parseArgs(argv) {
	const out = {};
	for (let i = 2; i < argv.length; i += 2) {
		const key = argv[i].replace(/^--/, '');
		out[key] = argv[i + 1];
	}
	return out;
}

function showdownCommit(showdownDir) {
	try {
		return execFileSync('git', ['-C', showdownDir, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
	} catch (err) {
		return null;
	}
}

/** Damage-relevant move fields. Anything omitted here is resolved by the worker. */
const MOVE_FIELDS = [
	'accuracy', 'basePower', 'category', 'type', 'target', 'priority', 'pp',
	'critRatio', 'willCrit', 'ohko', 'damage', 'multihit', 'multiaccuracy',
	'drain', 'recoil', 'struggleRecoil', 'hasCrashDamage', 'mindBlownRecoil',
	'ignoreImmunity', 'ignoreAbility', 'ignoreDefensive', 'ignoreEvasion',
	'ignoreNegativeOffensive', 'ignorePositiveDefensive', 'breaksProtect',
	'overrideOffensiveStat', 'overrideOffensivePokemon',
	'overrideDefensiveStat', 'overrideDefensivePokemon',
	'forceSTAB', 'thawsTarget', 'stallingMove', 'selfSwitch', 'sleepUsable',
	'smartTarget', 'spreadModifier', 'isNonstandard', 'isMax', 'isZ',
	'status', 'volatileStatus', 'sideCondition', 'slotCondition', 'weather',
	'terrain', 'pseudoWeather', 'forceSwitch', 'realMove', 'num', 'desc',
	'shortDesc', 'nonGhostTarget',
];

const MOVE_FLAGS = [
	'contact', 'protect', 'sound', 'punch', 'bullet', 'bite', 'pulse',
	'slicing', 'wind', 'powder', 'reflectable', 'bypasssub', 'charge',
	'recharge', 'defrost', 'dance', 'heal', 'mirror', 'snatch', 'gravity',
	'metronome', 'noassist', 'failencore', 'futuremove', 'wildmove',
];

function pickMove(move) {
	const out = {id: move.id, name: move.name};
	for (const key of MOVE_FIELDS) {
		const value = move[key];
		if (value === undefined || value === null) continue;
		if (typeof value === 'function') continue;
		out[key] = value;
	}
	const flags = {};
	for (const flag of MOVE_FLAGS) {
		if (move.flags && move.flags[flag]) flags[flag] = 1;
	}
	out.flags = flags;
	// Variable-power / variable-damage moves need a live battle context; mark
	// them so the Python side never treats the static basePower as the answer.
	out.has_base_power_callback = typeof move.basePowerCallback === 'function';
	out.has_damage_callback = typeof move.damageCallback === 'function';
	return out;
}

function pickSpecies(species) {
	return {
		id: species.id,
		name: species.name,
		base_species: species.baseSpecies,
		forme: species.forme || '',
		num: species.num,
		types: species.types.slice(),
		base_stats: Object.assign({}, species.baseStats),
		abilities: Object.assign({}, species.abilities),
		weightkg: species.weightkg,
		// Shedinja-style fixed maximum HP overrides the stat formula.
		max_hp_override: species.maxHP || null,
		required_item: species.requiredItem || null,
		required_items: species.requiredItems ? species.requiredItems.slice() : null,
		required_move: species.requiredMove || null,
		is_mega: !!(species.isMega || (species.forme || '').startsWith('Mega')),
		is_primal: !!species.isPrimal,
		battle_only: species.battleOnly || null,
		other_formes: species.otherFormes ? species.otherFormes.slice() : null,
		changes_from: species.changesFrom || null,
		is_nonstandard: species.isNonstandard || null,
		tier: species.tier || null,
		gen: species.gen,
	};
}

function pickItem(item) {
	return {
		id: item.id,
		name: item.name,
		mega_stone: item.megaStone || null,
		mega_evolves: item.megaEvolves || null,
		is_berry: !!item.isBerry,
		is_choice: !!item.isChoice,
		is_gem: !!item.isGem,
		is_pokeball: !!item.isPokeball,
		natural_gift: item.naturalGift || null,
		fling: item.fling || null,
		item_user: item.itemUser ? item.itemUser.slice() : null,
		on_plate: item.onPlate || null,
		on_memory: item.onMemory || null,
		is_nonstandard: item.isNonstandard || null,
		short_desc: item.shortDesc || item.desc || '',
		boosts: item.boosts || null,
	};
}

function abilityText(ability, dex) {
	// Mechanics live on Ability objects; English effects live in the pinned
	// Showdown text tables. Prefer an explicit Champions/mod field, then the
	// same-commit text dump. Never invent an effect.
	const fieldShort = String(ability.shortDesc || '').trim();
	const fieldDesc = String(ability.desc || '').trim();
	if (fieldShort || fieldDesc) {
		return {short_desc: fieldShort, desc: fieldDesc, description_source: 'ability_field'};
	}
	try {
		const text = dex.text.get(ability) || {};
		const shortDesc = String(text.shortDesc || '').trim();
		const desc = String(text.desc || '').trim();
		if (shortDesc || desc) {
			return {short_desc: shortDesc, desc, description_source: 'pinned_showdown_text'};
		}
	} catch (err) {
		// Leave empty; Python shows "Description unavailable".
	}
	return {short_desc: '', desc: '', description_source: ''};
}

function pickAbility(ability, dex) {
	const text = abilityText(ability, dex);
	return {
		id: ability.id,
		name: ability.name,
		short_desc: text.short_desc,
		desc: text.desc,
		description_source: text.description_source,
		description_schema: 1,
		is_nonstandard: ability.isNonstandard || null,
		suppress_weather: !!ability.suppressWeather,
		flags: Object.assign({}, ability.flags || {}),
	};
}

function main() {
	const args = parseArgs(process.argv);
	const showdownDir = path.resolve(args.showdown || 'C:/Projects/Fun/pokemon-showdown');
	const formatId = args.format || 'gen9championsvgc2026regmc';
	const outPath = path.resolve(args.out || 'data/battle_helper/champions_dex.json');

	const {Dex} = require(path.join(showdownDir, 'dist/sim/dex'));
	const format = Dex.formats.get(formatId);
	if (!format.exists) throw new Error(`Unknown format: ${formatId}`);
	const dex = Dex.mod(format.mod).includeData();
	const ruleTable = Dex.formats.getRuleTable(format);

	const species = {};
	for (const entry of dex.species.all()) species[entry.id] = pickSpecies(entry);
	const moves = {};
	for (const entry of dex.moves.all()) moves[entry.id] = pickMove(entry);
	const items = {};
	for (const entry of dex.items.all()) items[entry.id] = pickItem(entry);
	const abilities = {};
	for (const entry of dex.abilities.all()) abilities[entry.id] = pickAbility(entry, dex);

	const natures = {};
	for (const entry of dex.natures.all()) {
		natures[entry.id] = {id: entry.id, name: entry.name, plus: entry.plus || null, minus: entry.minus || null};
	}

	const types = {};
	for (const entry of dex.types.all()) {
		types[entry.id] = {
			id: entry.id,
			name: entry.name,
			damage_taken: Object.assign({}, entry.damageTaken || {}),
			is_nonstandard: entry.isNonstandard || null,
		};
	}

	// Mega stone -> forme map, resolved through the mod's own item table so a
	// Champions-specific stone list cannot drift from the engine.
	const mega_stones = {};
	for (const entry of dex.items.all()) {
		if (!entry.megaStone) continue;
		mega_stones[entry.id] = {
			item: entry.name,
			mega_species: entry.megaStone,
			base_species: entry.megaEvolves || null,
		};
	}

	const body = {
		schema_version: SCHEMA_VERSION,
		description_schema: 1,
		format: {
			id: format.id,
			name: format.name,
			mod: format.mod,
			game_type: format.gameType,
			level: ruleTable.adjustLevel || null,
			picked_team_size: ruleTable.pickedTeamSize || null,
			min_team_size: ruleTable.minTeamSize || null,
			// The single most important mechanical switch for stat math: with
			// levelclausemod absent, Champions stats do not scale with level.
			level_clause_mod: ruleTable.has('levelclausemod'),
			open_team_sheets: ruleTable.has('openteamsheets') || ruleTable.has('forceopenteamsheets'),
			ruleset: (format.ruleset || []).slice(),
		},
		stat_system: {
			// Mirrors mods/champions/scripts.ts statModify(); see stats.py.
			kind: 'champions_points',
			hp_offset: 75,
			other_offset: 20,
			max_per_stat: 32,
			max_total: 66,
			nature_plus_numerator: 110,
			nature_minus_numerator: 90,
		},
		natures,
		types,
		mega_stones,
		species,
		moves,
		items,
		abilities,
	};

	const canonical = JSON.stringify(body);
	const contentHash = crypto.createHash('sha256').update(canonical).digest('hex');
	const bundle = Object.assign({
		provenance: {
			showdown_dir: showdownDir,
			showdown_commit: showdownCommit(showdownDir),
			format_id: formatId,
			generated_at: new Date().toISOString(),
			generator: 'tools/champions_engine/dump_champions_dex.js',
			content_sha256: contentHash,
			description_schema: 1,
			description_source: 'pinned_showdown_text',
		},
	}, body);

	fs.mkdirSync(path.dirname(outPath), {recursive: true});
	fs.writeFileSync(outPath, JSON.stringify(bundle));
	process.stderr.write(
		`wrote ${outPath} (${(fs.statSync(outPath).size / 1e6).toFixed(2)} MB) ` +
		`species=${Object.keys(species).length} moves=${Object.keys(moves).length} ` +
		`items=${Object.keys(items).length} abilities=${Object.keys(abilities).length} ` +
		`sha256=${contentHash.slice(0, 12)}\n`
	);
}

main();
