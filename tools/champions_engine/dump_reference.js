'use strict';
/*
 * Generate reference fixtures straight from the pinned Showdown Champions
 * implementation, for the differential tests in
 * tests/test_battle_helper_reference.py.
 *
 * Two kinds of reference are produced:
 *
 *  1. stats  - every (base stat, stat points, nature) combination in the
 *              reachable Champions range, computed by battle.spreadModify. This
 *              is what pins src/battle_helper/stats.py to the mod's own
 *              statModify() rather than to a re-derivation of it.
 *  2. boards - full damage-roll ladders and effective Speeds for reviewed
 *              boards, so the Python aggregation layer can be checked against
 *              the simulator without needing Node at test time.
 *
 * Usage:
 *   node tools/champions_engine/dump_reference.js \
 *     --showdown vendor/showdown-engine/node_modules/pokemon-showdown \
 *     --format <BATTLE_FORMAT from config/settings.py> \
 *     --boards tests/fixtures/battle_helper/reference_boards.json \
 *     --out tests/fixtures/battle_helper/reference_expected.json
 *
 * Normally run through `python scripts/refresh_battle_helper_data.py --reference`.
 */

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

function parseArgs(argv) {
	const out = {};
	for (let i = 2; i < argv.length; i += 2) out[argv[i].replace(/^--/, '')] = argv[i + 1];
	return out;
}

const ARGS = parseArgs(process.argv);
const {STAT_IDS, requiredArg, rollLadder, showdownCommit, zeroStats: zero} = require('./sim_support');

const SHOWDOWN_DIR = path.resolve(requiredArg(ARGS, 'showdown', 'dump_reference'));
const FORMAT = requiredArg(ARGS, 'format', 'dump_reference');

const {Battle} = require(path.join(SHOWDOWN_DIR, 'dist/sim/battle'));
const {Dex} = require(path.join(SHOWDOWN_DIR, 'dist/sim/dex'));

function commit() {
	return showdownCommit(SHOWDOWN_DIR);
}

function scratchBattle() {
	const set = {
		name: 'scratch', species: 'Ditto', item: '', ability: 'Limber', moves: ['Splash'],
		nature: 'Serious', evs: zero(0), ivs: zero(31), level: 50,
	};
	const team = [];
	for (let i = 0; i < 6; i++) team.push(Object.assign({}, set, {name: `scratch${i}`}));
	const battle = new Battle({formatid: FORMAT, strictChoices: false, debug: false, send: () => {}});
	battle.setPlayer('p1', {name: 'a', team});
	battle.setPlayer('p2', {name: 'b', team});
	return battle;
}

/*
 * Champions stats do not depend on level or IVs, so the reachable input space is
 * small enough to enumerate exhaustively: every base stat value that appears in
 * the dex, every legal stat point count, and every nature effect.
 */
function statReference(battle) {
	// Champions stats depend only on the base stat, the point count and whether
	// the nature raises, lowers or ignores that stat, so every base value that
	// exists in the dex is enumerated against every legal point count. The rows
	// are packed as [base, points, hp, neutral, raised, lowered] to keep the
	// committed fixture small while staying exhaustive.
	const baseValues = new Set();
	for (const species of Dex.mod(Dex.formats.get(FORMAT).mod).species.all()) {
		for (const stat of STAT_IDS) baseValues.add(species.baseStats[stat]);
	}
	const rows = [];
	for (const base of [...baseValues].sort((a, b) => a - b)) {
		for (let points = 0; points <= 32; points++) {
			const evs = zero(0);
			evs.hp = points;
			evs.atk = points;
			const baseStats = zero(base);
			const neutral = {species: 'Ditto', level: 50, nature: 'Serious', evs, ivs: zero(31)};
			const raised = {species: 'Ditto', level: 50, nature: 'Adamant', evs, ivs: zero(31)};
			const lowered = {species: 'Ditto', level: 50, nature: 'Modest', evs, ivs: zero(31)};
			rows.push([
				base,
				points,
				battle.statModify(baseStats, neutral, 'hp'),
				battle.statModify(baseStats, neutral, 'atk'),
				battle.statModify(baseStats, raised, 'atk'),
				battle.statModify(baseStats, lowered, 'atk'),
			]);
		}
	}
	return {columns: ['base', 'points', 'hp', 'neutral', 'raised', 'lowered'], rows};
}

function buildBoard(board) {
	const battle = new Battle({formatid: FORMAT, strictChoices: false, debug: false, send: () => {}});
	const teams = [[], []];
	board.sides.forEach((side, index) => {
		for (const entity of side) {
			teams[index].push({
				name: entity.entity_id,
				species: entity.species,
				item: entity.item || '',
				ability: entity.ability || '',
				moves: entity.moves && entity.moves.length ? entity.moves : ['Splash'],
				nature: entity.nature || 'Serious',
				evs: Object.assign(zero(0), entity.stat_points || {}),
				ivs: zero(31),
				level: entity.level || 50,
			});
		}
		while (teams[index].length < 6) {
			teams[index].push({
				name: `__pad${index}_${teams[index].length}`, species: 'Ditto', item: '', ability: 'Limber',
				moves: ['Splash'], nature: 'Serious', evs: zero(0), ivs: zero(31), level: 50,
			});
		}
	});
	battle.setPlayer('p1', {name: 'p1', team: teams[0]});
	battle.setPlayer('p2', {name: 'p2', team: teams[1]});
	battle.choose('p1', 'team 1234');
	battle.choose('p2', 'team 1234');

	const byId = new Map();
	for (const side of battle.sides) {
		for (const mon of side.pokemon) byId.set(mon.set.name, mon);
	}

	for (const side of battle.sides) {
		for (const mon of side.active) if (mon) mon.clearVolatile(false);
		side.sideConditions = {};
	}
	battle.field.weather = '';
	battle.field.weatherState = {id: ''};
	battle.field.terrain = '';
	battle.field.terrainState = {id: ''};
	battle.field.pseudoWeather = {};

	const field = board.field || {};
	if (field.weather) {
		battle.field.weather = Dex.toID(field.weather);
		battle.field.weatherState = {id: Dex.toID(field.weather), duration: field.weather_duration};
	}
	if (field.terrain) {
		battle.field.terrain = Dex.toID(field.terrain);
		battle.field.terrainState = {id: Dex.toID(field.terrain), duration: field.terrain_duration};
	}
	for (const [id, duration] of Object.entries(field.pseudo_weather || {})) {
		battle.field.pseudoWeather[Dex.toID(id)] = {id: Dex.toID(id), duration};
	}
	(board.side_conditions || []).forEach((conditions, index) => {
		for (const [id, value] of Object.entries(conditions || {})) {
			battle.sides[index].sideConditions[Dex.toID(id)] = {id: Dex.toID(id), duration: value};
		}
	});

	board.sides.flat().forEach(entity => {
		const mon = byId.get(entity.entity_id);
		if (!mon) throw new Error(`entity ${entity.entity_id} missing after team preview`);
		const state = entity.state || {};
		if (state.boosts) for (const [key, value] of Object.entries(state.boosts)) mon.boosts[key] = value;
		if (state.status) {
			mon.status = Dex.toID(state.status);
			mon.statusState = {id: mon.status, target: mon};
		}
		if (typeof state.hp === 'number') mon.hp = Math.min(mon.maxhp, state.hp);
		for (const volatile of state.volatiles || []) mon.addVolatile(Dex.toID(volatile));
		if (state.mega) {
			const forme = battle.actions.canMegaEvo(mon);
			if (!forme) throw new Error(`${entity.entity_id} cannot Mega Evolve`);
			mon.formeChange(Dex.species.get(forme), battle.effect, true);
			const ability = Dex.species.get(forme).abilities['0'];
			if (ability) {
				mon.ability = Dex.toID(ability);
				mon.baseAbility = mon.ability;
				mon.abilityState = {id: mon.ability, target: mon};
			}
		}
	});

	return {battle, byId};
}

function boardReference(board) {
	const {battle, byId} = buildBoard(board);
	const stats = {};
	const speeds = {};
	for (const entity of board.sides.flat()) {
		const mon = byId.get(entity.entity_id);
		stats[entity.entity_id] = Object.assign({hp: mon.maxhp}, mon.storedStats);
		if (mon.isActive) {
			speeds[entity.entity_id] = {
				stored_spe: mon.storedStats.spe,
				effective_spe: mon.getStat('spe', false, false),
				action_speed: mon.getActionSpeed(),
			};
		}
	}
	const damage = [];
	for (const query of board.queries || []) {
		const attacker = byId.get(query.attacker);
		const target = byId.get(query.target);
		damage.push({
			query_id: query.query_id,
			attacker: query.attacker,
			target: query.target,
			move: query.move,
			target_max_hp: target.maxhp,
			rolls: rollLadder(battle, attacker, target, query.move, {
				crit: !!query.crit,
				spreadHit: !!query.spread_hit,
			}).rolls,
			priority: (() => {
				const move = battle.dex.getActiveMove(query.move);
				let priority = battle.dex.moves.get(move.id).priority;
				priority = battle.singleEvent('ModifyPriority', move, null, attacker, null, null, priority);
				return battle.runEvent('ModifyPriority', attacker, null, move, priority);
			})(),
		});
	}
	return {
		board_id: board.board_id,
		stats,
		speeds,
		trick_room: !!battle.field.getPseudoWeather('trickroom'),
		damage,
	};
}

function main() {
	const boardsPath = ARGS.boards ? path.resolve(ARGS.boards) : null;
	const outPath = path.resolve(ARGS.out || 'tests/fixtures/battle_helper/reference_expected.json');
	const battle = scratchBattle();

	const payload = {
		provenance: {
			showdown_commit: commit(),
			format_id: FORMAT,
			generated_at: new Date().toISOString(),
			generator: 'tools/champions_engine/dump_reference.js',
		},
		stat_reference: statReference(battle),
		boards: [],
	};

	if (boardsPath) {
		const boards = JSON.parse(fs.readFileSync(boardsPath, 'utf8'));
		for (const board of boards.boards || []) payload.boards.push(boardReference(board));
	}

	const body = JSON.stringify(payload);
	payload.provenance.content_sha256 = crypto.createHash('sha256').update(body).digest('hex');
	fs.mkdirSync(path.dirname(outPath), {recursive: true});
	fs.writeFileSync(outPath, JSON.stringify(payload));
	process.stderr.write(
		`wrote ${outPath} (${(fs.statSync(outPath).size / 1e3).toFixed(0)} kB): ` +
		`${payload.stat_reference.rows.length} stat rows, ${payload.boards.length} boards\n`
	);
}

main();
