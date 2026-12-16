'use strict';
/*
 * Battle-helper calculation worker.
 *
 * Runs the *pinned Pokemon Showdown Champions implementation* as the damage and
 * speed engine, and answers batched queries over JSON-lines stdin/stdout.
 *
 * Why the simulator instead of @smogon/calc: Champions replaces the stat
 * formula (mods/champions/scripts.ts statModify) and edits moves, items and
 * abilities. @smogon/calc ships no Champions data layer, so it would have to be
 * patched and then validated against this same checkout anyway. Driving the
 * simulator makes the reference and the engine one artifact.
 *
 * Protocol
 *   in : one JSON object per line, {"id": <int>, "op": <string>, ...}
 *   out: one JSON object per line, {"id": <int>, "ok": true, "result": {...}}
 *        or {"id": <int>, "ok": false, "error": {"code": ..., "message": ...}}
 *
 * stdout carries protocol messages only; every log goes to stderr.
 */

const path = require('path');
const readline = require('readline');

const {
	ROLL_COUNT,
	STAT_IDS,
	captureBoard,
	hpFromPercent,
	prepareCalcMove,
	requiredArg,
	restoreBoard,
	rollLadder,
	zeroStats,
} = require('./sim_support');

const PROTOCOL_VERSION = 1;

// stdout is reserved for the protocol.
const realLog = console.log.bind(console);
console.log = (...args) => process.stderr.write(args.map(String).join(' ') + '\n');
console.info = console.log;
console.warn = console.log;

function parseArgs(argv) {
	const out = {};
	for (let i = 2; i < argv.length; i += 2) out[argv[i].replace(/^--/, '')] = argv[i + 1];
	return out;
}

const ARGS = parseArgs(process.argv);
const SHOWDOWN_DIR = path.resolve(requiredArg(ARGS, 'showdown', 'engine_worker'));
const DEFAULT_FORMAT = requiredArg(ARGS, 'format', 'engine_worker');

const {Battle} = require(path.join(SHOWDOWN_DIR, 'dist/sim/battle'));
const {Dex} = require(path.join(SHOWDOWN_DIR, 'dist/sim/dex'));
const {toID} = require(path.join(SHOWDOWN_DIR, 'dist/sim/dex-data'));

/*
 * Interception we model explicitly. Anything outside this table that owns an
 * interception handler is reported as `unmodeled_intercept` rather than being
 * silently ignored, because a damage number alone must never imply the attack
 * connects.
 *
 * Ground immunity (Levitate, Air Balloon, Magnet Rise) is already handled by
 * Pokemon#runImmunity via isGrounded(), so it is not repeated here.
 */
const ABSORB_ABILITIES = {
	waterabsorb: {type: 'Water', effect: 'heal'},
	voltabsorb: {type: 'Electric', effect: 'heal'},
	dryskin: {type: 'Water', effect: 'heal'},
	eartheater: {type: 'Ground', effect: 'heal'},
	flashfire: {type: 'Fire', effect: 'boost'},
	sapsipper: {type: 'Grass', effect: 'boost'},
	stormdrain: {type: 'Water', effect: 'boost_redirect'},
	lightningrod: {type: 'Electric', effect: 'boost_redirect'},
	motordrive: {type: 'Electric', effect: 'boost'},
	wellbakedbody: {type: 'Fire', effect: 'boost'},
	thermalexchange: {type: 'Fire', effect: 'boost_not_immune'},
	steamengine: {type: 'Fire', effect: 'boost_not_immune'},
	windrider: {flag: 'wind', effect: 'boost'},
	bulletproof: {flag: 'bullet', effect: 'immune'},
	soundproof: {flag: 'sound', effect: 'immune'},
	overcoat: {flag: 'powder', effect: 'immune'},
	wonderguard: {effect: 'only_supereffective'},
};

const PRIORITY_BLOCK_ABILITIES = {
	dazzling: true, queenlymajesty: true, armortail: true,
};

const REDIRECT_ABILITIES = {
	stormdrain: 'Water', lightningrod: 'Electric',
};

const INTERCEPT_HANDLER_KEYS = [
	'onTryHit', 'onTryHitPriority', 'onFoeTryMove', 'onDamage', 'onTryEatItem',
	'onAnyRedirectTarget', 'onFoeBeforeMove',
];

/*
 * Every ability and item in the pinned mod that owns an interception handler is
 * classified here, so the helper can say which ones change a damage roll, which
 * only change whether the target survives it, and which are irrelevant to a
 * damaging move. Anything new upstream falls through to `unmodeled`, which the
 * UI shows as an explicit gap rather than assuming it does nothing.
 *
 *   damage_absorbed  - handled by ABSORB_ABILITIES; the attack deals no damage
 *   priority_block   - blocks priority moves from foes
 *   survival         - may prevent a KO or heal after the hit (roll unchanged)
 *   blocks_first_hit - negates the first damaging hit entirely
 *   residual_only    - only affects indirect/residual damage
 *   status_only      - only intercepts status/powder/ally moves
 */
const INTERCEPT_CLASSIFICATION = {
	ability: {
		armortail: 'priority_block', dazzling: 'priority_block', queenlymajesty: 'priority_block',
		angershell: 'survival', berserk: 'survival', gluttony: 'survival', ripen: 'survival',
		sturdy: 'survival',
		disguise: 'blocks_first_hit', iceface: 'blocks_first_hit',
		heatproof: 'residual_only', magicguard: 'residual_only', poisonheal: 'residual_only',
		rockhead: 'residual_only',
		goodasgold: 'status_only', magicbounce: 'status_only', oblivious: 'status_only',
		rebound: 'status_only', mountaineer: 'status_only',
		telepathy: 'ally_move_block',
	},
	item: {
		focusband: 'survival', focussash: 'survival',
		aguavberry: 'survival', figyberry: 'survival', iapapaberry: 'survival',
		magoberry: 'survival', wikiberry: 'survival', enigmaberry: 'survival',
		oranberry: 'survival', sitrusberry: 'survival', berry: 'survival', goldberry: 'survival',
		safetygoggles: 'status_only',
	},
};

const BOOSTABLE = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'];
const LAYERED_SIDE_CONDITIONS = {spikes: 3, toxicspikes: 2};

class EngineError extends Error {
	constructor(code, message) {
		super(message);
		this.code = code;
	}
}

/** Champions spreads are pasted as `EVs:` but are stat points; pass them through unchanged. */
function buildSet(entity, level) {
	const set = entity.set || {};
	const species = Dex.species.get(set.species || set.name || '');
	if (!species.exists) throw new EngineError('unknown_species', `Unknown species: ${set.species}`);
	const evs = Object.assign(zeroStats(0), set.stat_points || set.evs || {});
	const ivs = Object.assign(zeroStats(31), set.ivs || {});
	return {
		name: entity.entity_id,
		species: species.name,
		item: set.item || '',
		ability: set.ability || '',
		moves: (set.moves && set.moves.length ? set.moves : ['Splash']).slice(0, 4),
		nature: set.nature || 'Serious',
		gender: set.gender || '',
		evs,
		ivs,
		level: set.level || level || 50,
		teraType: set.tera_type || undefined,
		happiness: set.happiness === undefined ? 255 : set.happiness,
	};
}

function paddingSet(index, level) {
	return {
		name: `__pad${index}`,
		species: 'Ditto',
		item: '',
		ability: 'Limber',
		moves: ['Splash'],
		nature: 'Serious',
		evs: zeroStats(0),
		ivs: zeroStats(31),
		level: level || 50,
		happiness: 255,
	};
}

class EngineContext {
	constructor(id, payload) {
		this.id = id;
		this.warnings = [];
		this.unsupported = [];
		this.formatId = payload.format_id || DEFAULT_FORMAT;
		const format = Dex.formats.get(this.formatId);
		if (!format.exists) throw new EngineError('unknown_format', `Unknown format: ${this.formatId}`);
		const ruleTable = Dex.formats.getRuleTable(format);
		this.level = ruleTable.adjustLevel || 50;
		this.entityIndex = new Map(); // entity_id -> Pokemon
		this.entityPayload = new Map(); // entity_id -> payload entity
		this.build(payload);
	}

	build(payload) {
		const sides = payload.sides || [];
		if (sides.length !== 2) throw new EngineError('bad_context', 'context requires exactly two sides');

		const teams = [];
		const order = [];
		for (const side of sides) {
			const actives = side.actives || [];
			const byId = new Map();
			for (const entity of side.team || []) byId.set(entity.entity_id, entity);
			const ordered = [];
			for (const activeId of actives) {
				const entity = byId.get(activeId);
				if (!entity) throw new EngineError('bad_context', `active ${activeId} is not in its side team`);
				ordered.push(entity);
				byId.delete(activeId);
			}
			for (const entity of byId.values()) ordered.push(entity);
			const sets = ordered.map(entity => buildSet(entity, this.level));
			// Min Team Size = 6 and Picked Team Size = 4: pad unknown bench slots
			// so team preview can resolve. Padding never becomes active.
			let pad = 0;
			while (sets.length < 6) sets.push(paddingSet(pad++, this.level));
			if (pad) this.warnings.push({code: 'bench_padded', side: side.player, count: pad});
			teams.push({sets, ordered});
			order.push(ordered);
		}

		this.battle = new Battle({
			formatid: this.formatId,
			strictChoices: false,
			debug: false,
			send: () => {},
		});
		this.battle.setPlayer('p1', {name: 'helper-p1', team: teams[0].sets});
		this.battle.setPlayer('p2', {name: 'helper-p2', team: teams[1].sets});
		this.battle.choose('p1', 'team 1234');
		this.battle.choose('p2', 'team 1234');
		if (this.battle.requestState !== 'move') {
			throw new EngineError('context_start_failed', `battle did not reach move state (${this.battle.requestState})`);
		}

		// Picked Team Size = 4 truncates side.pokemon at team preview, so entities
		// are matched by set name rather than by their pre-choice index.
		for (let s = 0; s < 2; s++) {
			const byName = new Map();
			for (const mon of this.battle.sides[s].pokemon) byName.set(mon.set.name, mon);
			for (const entity of order[s]) {
				const mon = byName.get(entity.entity_id);
				if (!mon) {
					this.warnings.push({code: 'entity_outside_picked_team', entity_id: entity.entity_id});
					continue;
				}
				this.entityIndex.set(entity.entity_id, mon);
				this.entityPayload.set(entity.entity_id, entity);
				mon.helperEntityId = entity.entity_id;
			}
		}

		this.normalize(payload);
	}

	/*
	 * Team-preview switch-ins fire real abilities (Intimidate, weather setters,
	 * Booster Energy). The helper must show the *observed* board, so every field,
	 * side and per-Pokemon value is overwritten from the request afterwards.
	 */
	normalize(payload) {
		const battle = this.battle;

		for (const side of battle.sides) {
			for (const mon of side.active) {
				if (!mon) continue;
				mon.clearVolatile(false);
			}
			side.sideConditions = {};
			side.slotConditions = [{}, {}];
		}
		battle.field.weather = '';
		battle.field.weatherState = {id: ''};
		battle.field.terrain = '';
		battle.field.terrainState = {id: ''};
		battle.field.pseudoWeather = {};

		const field = payload.field || {};
		this.applyWeather(field);
		this.applyTerrain(field);
		for (const [id, duration] of Object.entries(field.pseudo_weather || {})) {
			const condition = Dex.conditions.get(id);
			if (!condition.exists) {
				this.unsupported.push({code: 'unknown_pseudo_weather', value: id});
				continue;
			}
			battle.field.pseudoWeather[toID(id)] = {id: toID(id), duration: duration === null ? undefined : duration};
		}

		(payload.sides || []).forEach((side, index) => {
			const target = battle.sides[index];
			if (typeof side.total_fainted === 'number') {
				target.totalFainted = Math.max(0, Math.floor(side.total_fainted));
			}
			for (const [rawId, value] of Object.entries(side.side_conditions || {})) {
				const id = toID(rawId);
				if (!value) continue;
				const condition = Dex.conditions.get(id);
				if (!condition.exists) {
					this.unsupported.push({code: 'unknown_side_condition', value: rawId});
					continue;
				}
				const entry = {id, duration: typeof value === 'number' ? value : undefined};
				if (LAYERED_SIDE_CONDITIONS[id]) {
					entry.layers = typeof value === 'number' ? Math.min(value, LAYERED_SIDE_CONDITIONS[id]) : 1;
					entry.duration = undefined;
				}
				target.sideConditions[id] = entry;
			}
		});

		for (const [entityId, mon] of this.entityIndex.entries()) {
			this.applyMonState(entityId, mon, (this.entityPayload.get(entityId) || {}).state || {});
		}
		battle.log.length = 0;
	}

	applyWeather(field) {
		const raw = field.weather ? toID(field.weather) : '';
		if (!raw) return;
		const condition = Dex.conditions.get(raw);
		if (!condition.exists) {
			this.unsupported.push({code: 'unknown_weather', value: field.weather});
			return;
		}
		this.battle.field.weather = raw;
		this.battle.field.weatherState = {
			id: raw,
			duration: field.weather_duration === null ? undefined : field.weather_duration,
		};
	}

	applyTerrain(field) {
		const raw = field.terrain ? toID(field.terrain) : '';
		if (!raw) return;
		const condition = Dex.conditions.get(raw);
		if (!condition.exists) {
			this.unsupported.push({code: 'unknown_terrain', value: field.terrain});
			return;
		}
		this.battle.field.terrain = raw;
		this.battle.field.terrainState = {
			id: raw,
			duration: field.terrain_duration === null ? undefined : field.terrain_duration,
		};
	}

	applyMonState(entityId, mon, state) {
		// Mega first: setSpecies recomputes stored stats from the new base stats,
		// so an explicit stat override has to be applied after the forme change.
		if (state.mega || state.species) {
			this.applyForme(entityId, mon, state);
		}

		if (state.ability) {
			const ability = Dex.abilities.get(state.ability);
			if (!ability.exists) {
				this.unsupported.push({code: 'unknown_ability', entity_id: entityId, value: state.ability});
			} else if (!(mon.megaApplied && this.isBaseFormeAbility(mon, ability.id))) {
				mon.ability = ability.id;
				mon.baseAbility = ability.id;
				mon.abilityState = {id: ability.id, target: mon};
			}
		}
		if (Array.isArray(state.types) && state.types.length) {
			const types = state.types.map(raw => Dex.types.get(raw));
			if (types.some(type => !type.exists)) {
				this.unsupported.push({code: 'unknown_observed_type', entity_id: entityId, value: state.types});
			} else {
				const observed = types.map(type => type.name);
				if (observed.join('/') !== mon.types.join('/')) {
					mon.setType(observed, true);
					// A non-base observed type on Libero/Protean means the one-use
					// switch-in change already happened; future moves keep this type.
					if (mon.ability === 'libero' || mon.ability === 'protean') {
						mon.abilityState[mon.ability] = true;
					}
				}
			}
		}

		if (state.item !== undefined && state.item !== null) {
			if (state.item === '') {
				mon.item = '';
				mon.itemState = {id: '', target: mon};
			} else {
				const item = Dex.items.get(state.item);
				if (!item.exists) {
					this.unsupported.push({code: 'unknown_item', entity_id: entityId, value: state.item});
				} else {
					mon.item = item.id;
					mon.itemState = {id: item.id, target: mon};
				}
			}
		}

		if (state.final_stats) {
			// "Exact displayed stats" path: raw stats are stored, never re-derived.
			for (const stat of STAT_IDS) {
				if (state.final_stats[stat] === undefined) continue;
				if (stat === 'hp') continue;
				mon.storedStats[stat] = state.final_stats[stat];
				mon.baseStoredStats[stat] = state.final_stats[stat];
			}
			if (state.final_stats.hp !== undefined) {
				mon.baseMaxhp = state.final_stats.hp;
				mon.maxhp = state.final_stats.hp;
				mon.hp = Math.min(mon.hp, mon.maxhp);
			}
		}

		if (state.status !== undefined && state.status !== null) {
			const id = toID(state.status);
			if (!id) {
				mon.status = '';
				mon.statusState = {id: '', target: mon};
			} else if (!Dex.conditions.get(id).exists) {
				this.unsupported.push({code: 'unknown_status', entity_id: entityId, value: state.status});
			} else {
				mon.status = id;
				mon.statusState = {id, target: mon};
				if (id === 'tox') mon.statusState.stage = state.toxic_stage || 1;
				if (id === 'slp') mon.statusState.time = state.sleep_turns || 2;
			}
		}

		if (state.boosts) {
			for (const key of BOOSTABLE) {
				mon.boosts[key] = Math.max(-6, Math.min(6, Number(state.boosts[key] || 0)));
			}
		}

		if (typeof state.hp === 'number') {
			mon.hp = Math.max(0, Math.min(mon.maxhp, Math.round(state.hp)));
		} else if (typeof state.hp_percent === 'number') {
			const resolved = hpFromPercent(
				mon.maxhp, state.hp_percent, state.hp_rounding, state.hp_preference || 'high'
			);
			if (resolved === null) {
				this.unsupported.push({code: 'hp_percent_unresolvable', entity_id: entityId, value: state.hp_percent});
			} else {
				mon.hp = resolved;
			}
		}
		if (state.fainted) {
			mon.hp = 0;
			mon.fainted = true;
		} else if (mon.hp > 0) {
			mon.fainted = false;
		}
		if (typeof state.times_attacked === 'number') mon.timesAttacked = state.times_attacked;
		if (typeof state.newly_switched === 'boolean') mon.newlySwitched = state.newly_switched;
		if (typeof state.active_turns === 'number') mon.activeTurns = state.active_turns;

		for (const raw of state.volatiles || []) {
			const id = toID(raw);
			if (!Dex.conditions.get(id).exists) {
				this.unsupported.push({code: 'unknown_volatile', entity_id: entityId, value: raw});
				continue;
			}
			try {
				mon.addVolatile(id);
			} catch (err) {
				this.unsupported.push({code: 'volatile_apply_failed', entity_id: entityId, value: raw, detail: String(err.message || err)});
				continue;
			}
			if (!mon.volatiles[id]) {
				this.unsupported.push({code: 'volatile_rejected', entity_id: entityId, value: raw});
			}
		}
	}

	applyForme(entityId, mon, state) {
		let targetSpecies = state.species ? Dex.species.get(state.species) : null;
		if (state.mega && (!targetSpecies || !targetSpecies.exists || !targetSpecies.isMega)) {
			const forme = this.battle.actions.canMegaEvo(mon);
			targetSpecies = forme ? Dex.species.get(forme) : null;
		}
		if (!targetSpecies || !targetSpecies.exists) {
			if (state.mega) {
				this.unsupported.push({code: 'mega_forme_unresolved', entity_id: entityId, value: state.species || mon.species.name});
			} else if (state.species) {
				this.unsupported.push({code: 'unknown_species', entity_id: entityId, value: state.species});
			}
			return;
		}
		if (targetSpecies.id === mon.species.id) return;
		mon.formeChange(targetSpecies, this.battle.effect, true);
		const abilitySlot = targetSpecies.abilities['0'];
		if (abilitySlot) {
			mon.ability = toID(abilitySlot);
			mon.baseAbility = mon.ability;
			mon.abilityState = {id: mon.ability, target: mon};
		}
		mon.megaApplied = true;
	}

	isBaseFormeAbility(mon, abilityId) {
		const current = Dex.species.get(mon.species);
		const baseName = current.baseSpecies || current.name;
		if (!current.isMega || toID(baseName) === current.id) return false;
		const megaIds = new Set(
			Object.values(current.abilities || {}).map(name => toID(name)).filter(Boolean)
		);
		if (megaIds.has(abilityId)) return false;
		const base = Dex.species.get(baseName);
		const baseIds = new Set(
			Object.values((base && base.abilities) || {}).map(name => toID(name)).filter(Boolean)
		);
		return baseIds.has(abilityId);
	}

	pokemon(entityId) {
		const mon = this.entityIndex.get(entityId);
		if (!mon) throw new EngineError('unknown_entity', `Unknown entity: ${entityId}`);
		return mon;
	}

	statsReport() {
		const out = {};
		for (const [entityId, mon] of this.entityIndex.entries()) {
			out[entityId] = {
				species: mon.species.name,
				types: mon.getTypes().slice(),
				level: mon.level,
				stored_stats: Object.assign({hp: mon.maxhp}, mon.storedStats),
				max_hp: mon.maxhp,
				hp: mon.hp,
				ability: mon.ability,
				item: mon.item,
				status: mon.status,
				boosts: Object.assign({}, mon.boosts),
				volatiles: Object.keys(mon.volatiles),
				fainted: !!mon.fainted,
				is_active: mon.isActive,
				weight_kg: mon.getWeight() / 10,
			};
		}
		return out;
	}

	fieldReport() {
		const battle = this.battle;
		return {
			weather: battle.field.weather || '',
			effective_weather: battle.field.effectiveWeather() || '',
			terrain: battle.field.terrain || '',
			pseudo_weather: Object.keys(battle.field.pseudoWeather),
			trick_room: !!battle.field.getPseudoWeather('trickroom'),
			side_conditions: battle.sides.map(side => Object.keys(side.sideConditions)),
		};
	}

	/** Effective and action Speed straight from the simulator's own accessors. */
	speedReport() {
		const out = {};
		for (const [entityId, mon] of this.entityIndex.entries()) {
			if (!mon.isActive) continue;
			out[entityId] = {
				stored_spe: mon.storedStats.spe,
				boost_stage: mon.boosts.spe,
				effective_spe: mon.getStat('spe', false, false),
				unboosted_spe: mon.getStat('spe', true, false),
				action_speed: mon.getActionSpeed(),
			};
		}
		return {speeds: out, trick_room: !!this.battle.field.getPseudoWeather('trickroom')};
	}

	/*
	 * Action priority, resolved the way BattleQueue#resolveAction does, so
	 * terrain- and ability-conditional priority (Grassy Glide, Prankster) is not
	 * read off a static table.
	 */
	priorityFor(mon, moveName) {
		const move = this.battle.dex.getActiveMove(moveName);
		let priority = this.battle.dex.moves.get(move.id).priority;
		priority = this.battle.singleEvent('ModifyPriority', move, null, mon, null, null, priority);
		priority = this.battle.runEvent('ModifyPriority', mon, null, move, priority);
		return {
			base_priority: this.battle.dex.moves.get(move.id).priority,
			effective_priority: priority,
			fractional_priority: move.fractionalPriority || 0,
		};
	}

	liveOpposingCount(attacker) {
		const foeSide = attacker.side.foe;
		return foeSide.active.filter(mon => mon && mon.hp > 0 && !mon.fainted).length;
	}

	/** Does this move hit more than one target from where it is being used? */
	autoSpread(attacker, move) {
		if (move.target === 'allAdjacentFoes') return this.liveOpposingCount(attacker) > 1;
		if (move.target === 'allAdjacent') {
			const allies = attacker.side.active.filter(mon => mon && mon !== attacker && mon.hp > 0 && !mon.fainted).length;
			return this.liveOpposingCount(attacker) + allies > 1;
		}
		return false;
	}

	/*
	 * Interception feasibility. Damage numbers describe an attack that lands;
	 * this describes whether it can land at all, and says so explicitly when the
	 * defending ability or item owns a handler this worker does not model.
	 */
	feasibility(attacker, target, move) {
		const notes = [];
		const unmodeled = [];
		const ability = Dex.abilities.get(target.ability);
		const item = Dex.items.get(target.item);
		const moveType = move.type;

		const absorb = ABSORB_ABILITIES[ability.id];
		let abilityImmune = false;
		if (absorb) {
			const typeMatch = absorb.type && absorb.type === moveType;
			const flagMatch = absorb.flag && move.flags && move.flags[absorb.flag];
			if (absorb.effect === 'only_supereffective') {
				const typeMod = target.runEffectiveness(move);
				if (typeMod <= 0) {
					abilityImmune = true;
					notes.push({code: 'wonder_guard_blocks'});
				}
			} else if ((typeMatch || flagMatch) && !move.ignoreAbility) {
				if (absorb.effect === 'boost_not_immune') {
					notes.push({code: 'ability_boosts_on_hit', ability: ability.id});
				} else {
					abilityImmune = true;
					notes.push({code: 'ability_absorbs', ability: ability.id, effect: absorb.effect});
				}
			}
		}

		const survivalModifiers = [];
		for (const [holder, data] of [['ability', ability], ['item', item]]) {
			if (!data.exists) continue;
			if (holder === 'ability' && ABSORB_ABILITIES[data.id]) continue;
			const handlers = INTERCEPT_HANDLER_KEYS.filter(key => typeof data[key] === 'function');
			if (!handlers.length) continue;
			const kind = (INTERCEPT_CLASSIFICATION[holder] || {})[data.id];
			if (!kind) {
				unmodeled.push({code: 'unmodeled_intercept', holder, id: data.id, handlers});
			} else if (kind === 'survival' || kind === 'blocks_first_hit') {
				survivalModifiers.push({holder, id: data.id, kind});
			} else if (kind === 'priority_block' || kind === 'ally_move_block') {
				notes.push({code: kind, holder, id: data.id});
			}
		}

		const foePriorityBlock = target.side.active.filter(
			mon => mon && mon.hp > 0 && PRIORITY_BLOCK_ABILITIES[Dex.abilities.get(mon.ability).id]
		).map(mon => ({entity_id: mon.helperEntityId, ability: mon.ability}));

		const redirectors = target.side.active.filter(mon => {
			if (!mon || mon.hp <= 0 || mon === target) return false;
			const redirectType = REDIRECT_ABILITIES[Dex.abilities.get(mon.ability).id];
			return redirectType && redirectType === moveType;
		}).map(mon => ({entity_id: mon.helperEntityId, ability: mon.ability}));

		return {
			ability_immune: abilityImmune,
			protect_available: !!(move.flags && move.flags.protect),
			protect_active: !!(target.volatiles['protect'] || target.volatiles['spikyshield'] ||
				target.volatiles['banefulbunker'] || target.volatiles['burningbulwark'] ||
				target.volatiles['silktrap'] || target.volatiles['kingsshield'] ||
				target.side.getSideCondition('wideguard') || target.side.getSideCondition('quickguard')),
			breaks_protect: !!move.breaksProtect,
			substitute_present: !!target.volatiles['substitute'],
			priority_block_candidates: foePriorityBlock,
			redirect_candidates: redirectors,
			survival_modifiers: survivalModifiers,
			notes,
			unmodeled_intercepts: unmodeled,
		};
	}

	/*
	 * A full damage-roll ladder. The simulator's randomizer consumes exactly one
	 * random(16); forcing that index yields the 16 published rolls, and willCrit
	 * is pinned so a stray crit roll cannot pollute the ladder.
	 */
	damageQuery(query) {
		const attacker = this.pokemon(query.attacker);
		const target = this.pokemon(query.target);
		const probe = this.battle.dex.getActiveMove(query.move);
		if (!probe.exists) throw new EngineError('unknown_move', `Unknown move: ${query.move}`);

		const result = {
			query_id: query.query_id,
			move: probe.id,
			move_name: probe.name,
			category: probe.category,
			move_type: probe.type,
			move_target: probe.target,
			static_base_power: probe.basePower,
			accuracy: probe.accuracy === true ? null : probe.accuracy,
			is_spread: query.spread_hit === undefined || query.spread_hit === null
				? this.autoSpread(attacker, probe)
				: !!query.spread_hit,
			unsupported: [],
			notes: [],
		};

		if (probe.category === 'Status') {
			result.status_move = true;
			result.rolls = [];
			result.feasibility = this.feasibility(attacker, target, probe);
			return result;
		}

		const previewSaved = captureBoard(this.battle);
		const prepared = prepareCalcMove(this.battle, attacker, target, query.move, {
			spreadHit: result.is_spread,
			basePowerOverride: query.base_power_override,
		});
		result.move_type = prepared.type;
		result.type_effectiveness_exponent = Math.max(-6, Math.min(6, target.runEffectiveness(prepared)));
		// runEffectiveness reports the type chart only; Ground/Levitate-style
		// immunity lives in runImmunity, so the multiplier has to combine both.
		result.type_immune = !target.runImmunity(prepared, false);
		result.type_effectiveness = result.type_immune ? 0 : Math.pow(2, result.type_effectiveness_exponent);
		result.feasibility = this.feasibility(attacker, target, prepared);
		this.battle.activeMove = null;
		restoreBoard(previewSaved);

		if (probe.has_damage_callback || typeof probe.damageCallback === 'function') {
			result.notes.push({code: 'fixed_or_derived_damage'});
		}
		if (typeof probe.basePowerCallback === 'function') {
			result.notes.push({code: 'variable_base_power'});
		}
		if (probe.multihit) {
			result.multihit = probe.multihit;
			result.notes.push({code: 'multihit_single_hit_rolls'});
		}

		if (result.type_immune) {
			result.rolls = [];
			result.immune = true;
			result.immune_reason = 'type_immunity';
			return result;
		}
		if (result.feasibility.ability_immune) {
			result.rolls = [];
			result.immune = true;
			result.immune_reason = 'ability_immunity';
			return result;
		}

		const helpingHand = !!query.helping_hand && !attacker.volatiles['helpinghand'];
		if (helpingHand) {
			try {
				attacker.addVolatile('helpinghand');
			} catch (err) {
				result.unsupported.push({code: 'helping_hand_failed', detail: String(err.message || err)});
			}
		}

		let plain;
		let critical;
		try {
			const options = {
				spreadHit: result.is_spread,
				basePowerOverride: query.base_power_override,
			};
			plain = rollLadder(this.battle, attacker, target, query.move, options);
			critical = rollLadder(this.battle, attacker, target, query.move, {...options, crit: true});
		} finally {
			if (helpingHand) attacker.removeVolatile('helpinghand');
		}

		result.rolls = plain.rolls;
		result.crit_rolls = critical.rolls;
		result.base_power = plain.basePower;
		if (plain.moveType) result.move_type = plain.moveType;
		result.target_max_hp = target.maxhp;
		result.target_current_hp = target.hp;
		if (plain.rolls.some(value => value === null)) {
			result.unsupported.push({code: 'non_numeric_damage'});
		}
		return result;
	}
}

class Engine {
	constructor() {
		this.contexts = new Map();
		this.nextContextId = 1;
		this.scratch = null;
	}

	scratchBattle(formatId) {
		if (this.scratch && this.scratch.formatId === formatId) return this.scratch.battle;
		const team = [];
		for (let i = 0; i < 6; i++) team.push(paddingSet(i, 50));
		const battle = new Battle({formatid: formatId, strictChoices: false, debug: false, send: () => {}});
		battle.setPlayer('p1', {name: 'scratch-p1', team});
		battle.setPlayer('p2', {name: 'scratch-p2', team});
		this.scratch = {formatId, battle};
		return battle;
	}

	handle(request) {
		switch (request.op) {
		case 'hello':
			return this.hello();
		case 'stats':
			return this.stats(request);
		case 'context.create':
			return this.createContext(request);
		case 'context.release':
			this.contexts.delete(request.context_id);
			return {released: request.context_id};
		case 'context.list':
			return {contexts: [...this.contexts.keys()]};
		case 'damage':
			return this.damage(request);
		case 'speed':
			return this.speed(request);
		case 'priority':
			return this.priority(request);
		case 'moveinfo':
			return this.moveInfo(request);
		default:
			throw new EngineError('unknown_op', `Unknown op: ${request.op}`);
		}
	}

	hello() {
		const format = Dex.formats.get(DEFAULT_FORMAT);
		const ruleTable = Dex.formats.getRuleTable(format);
		return {
			protocol_version: PROTOCOL_VERSION,
			engine: 'pokemon-showdown-sim',
			showdown_dir: SHOWDOWN_DIR,
			node_version: process.version,
			format_id: format.id,
			format_name: format.name,
			mod: format.mod,
			level: ruleTable.adjustLevel || null,
			level_clause_mod: ruleTable.has('levelclausemod'),
			roll_count: ROLL_COUNT,
		};
	}

	/** Stored stats for arbitrary sets, without building a battle. */
	stats(request) {
		const formatId = request.format_id || DEFAULT_FORMAT;
		const battle = this.scratchBattle(formatId);
		const out = [];
		for (const entry of request.sets || []) {
			const species = Dex.species.get(entry.species);
			if (!species.exists) {
				out.push({entity_id: entry.entity_id, error: 'unknown_species'});
				continue;
			}
			const set = buildSet({entity_id: entry.entity_id || 'set', set: entry}, request.level || 50);
			out.push({
				entity_id: entry.entity_id || null,
				species: species.name,
				base_stats: Object.assign({}, species.baseStats),
				stats: battle.spreadModify(species.baseStats, set),
			});
		}
		return {sets: out};
	}

	createContext(request) {
		const context = new EngineContext(this.nextContextId++, request);
		this.contexts.set(context.id, context);
		return {
			context_id: context.id,
			format_id: context.formatId,
			entities: context.statsReport(),
			field: context.fieldReport(),
			warnings: context.warnings,
			unsupported: context.unsupported,
		};
	}

	context(request) {
		const context = this.contexts.get(request.context_id);
		if (!context) throw new EngineError('unknown_context', `Unknown context: ${request.context_id}`);
		return context;
	}

	damage(request) {
		const context = this.context(request);
		const results = [];
		for (const query of request.queries || []) {
			try {
				results.push(context.damageQuery(query));
			} catch (err) {
				results.push({
					query_id: query.query_id,
					error: {code: err.code || 'query_failed', message: String(err.message || err)},
				});
			}
		}
		return {context_id: context.id, results};
	}

	speed(request) {
		const context = this.context(request);
		return Object.assign({context_id: context.id}, context.speedReport());
	}

	priority(request) {
		const context = this.context(request);
		const results = [];
		for (const query of request.queries || []) {
			try {
				const mon = context.pokemon(query.attacker);
				results.push(Object.assign(
					{query_id: query.query_id, attacker: query.attacker, move: toID(query.move)},
					context.priorityFor(mon, query.move)
				));
			} catch (err) {
				results.push({
					query_id: query.query_id,
					error: {code: err.code || 'query_failed', message: String(err.message || err)},
				});
			}
		}
		return {context_id: context.id, results};
	}

	moveInfo(request) {
		const dex = Dex.mod(Dex.formats.get(request.format_id || DEFAULT_FORMAT).mod);
		const out = [];
		for (const name of request.moves || []) {
			const move = dex.moves.get(name);
			if (!move.exists) {
				out.push({query: name, exists: false});
				continue;
			}
			out.push({
				query: name,
				exists: true,
				id: move.id,
				name: move.name,
				type: move.type,
				category: move.category,
				base_power: move.basePower,
				accuracy: move.accuracy === true ? null : move.accuracy,
				priority: move.priority,
				target: move.target,
				flags: Object.assign({}, move.flags),
				multihit: move.multihit || null,
				has_base_power_callback: typeof move.basePowerCallback === 'function',
				has_damage_callback: typeof move.damageCallback === 'function',
				short_desc: move.shortDesc || move.desc || '',
			});
		}
		return {moves: out};
	}
}

function main() {
	const engine = new Engine();
	const rl = readline.createInterface({input: process.stdin, terminal: false});
	rl.on('line', line => {
		const text = line.trim();
		if (!text) return;
		let request;
		try {
			request = JSON.parse(text);
		} catch (err) {
			process.stdout.write(JSON.stringify({
				id: null, ok: false, error: {code: 'bad_json', message: String(err.message || err)},
			}) + '\n');
			return;
		}
		try {
			const result = engine.handle(request);
			process.stdout.write(JSON.stringify({id: request.id === undefined ? null : request.id, ok: true, result}) + '\n');
		} catch (err) {
			process.stdout.write(JSON.stringify({
				id: request.id === undefined ? null : request.id,
				ok: false,
				error: {code: err.code || 'internal_error', message: String(err.message || err), stack: err.stack ? String(err.stack).split('\n').slice(0, 4) : undefined},
			}) + '\n');
		}
	});
	rl.on('close', () => process.exit(0));
	process.stderr.write(`champions engine worker ready (showdown=${SHOWDOWN_DIR})\n`);
	void realLog;
}

main();
