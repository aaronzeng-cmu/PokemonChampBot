'use strict';
/*
 * Helpers shared by the calculation worker and the reference dumper, so the two
 * cannot drift apart on the details that decide whether a number is right.
 *
 * The important one is state restoration. `battle.actions.getDamage` is not a
 * pure function: a resist berry such as Chople Berry reduces the hit *and*
 * consumes itself inside the damage calculation. Without restoring state between
 * calls, the first roll of a ladder gets the berry and the remaining fifteen do
 * not, which produces a ladder that no real hit could ever deal. Every roll must
 * therefore start from the same board.
 */

const STAT_IDS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const ROLL_COUNT = 16;

function zeroStats(value) {
	const out = {};
	for (const stat of STAT_IDS) out[stat] = value;
	return out;
}

/*
 * Displayed opposing HP is a percentage; the value behind it depends on the
 * candidate's maximum HP. The rounding rule the game uses is not yet verified, so
 * 'unverified' accepts floor, round and ceil and the caller picks which end of
 * the resulting interval to stand on.
 *
 * Mirrors compatible_hp_values() in src/battle_helper/stats.py.
 */
function displayedPercent(hp, maxHp, rule) {
	if (hp <= 0) return 0;
	let value;
	if (rule === 'ceil') value = Math.ceil(100 * hp / maxHp);
	else if (rule === 'round') value = Math.floor(100 * hp / maxHp + 0.5);
	else value = Math.floor(100 * hp / maxHp);
	return Math.max(0, Math.min(100, value));
}

function hpFromPercent(maxHp, percent, rounding, preference) {
	if (maxHp <= 0) return null;
	const clamped = Math.max(0, Math.min(100, Math.round(percent)));
	const rules = rounding === 'unverified' || !rounding ? ['floor', 'round', 'ceil'] : [rounding];
	const matches = [];
	for (let hp = 1; hp <= maxHp; hp++) {
		if (rules.some(rule => displayedPercent(hp, maxHp, rule) === clamped)) matches.push(hp);
	}
	// A bar can round down to 0% with its owner still standing; only when no
	// living value displays 0% does a zero mean fainted.
	if (!matches.length) return clamped === 0 ? 0 : null;
	return preference === 'low' ? matches[0] : matches[matches.length - 1];
}

/** Everything a damage calculation is known to be able to mutate. */
function captureMonState(mon) {
	const volatiles = {};
	for (const [id, state] of Object.entries(mon.volatiles || {})) {
		volatiles[id] = Object.assign({}, state);
	}
	return {
		mon,
		hp: mon.hp,
		fainted: mon.fainted,
		item: mon.item,
		itemState: Object.assign({}, mon.itemState),
		lastItem: mon.lastItem,
		usedItemThisTurn: mon.usedItemThisTurn,
		ateBerry: mon.ateBerry,
		status: mon.status,
		statusState: Object.assign({}, mon.statusState),
		ability: mon.ability,
		abilityState: Object.assign({}, mon.abilityState),
		speciesId: mon.species.id,
		boosts: Object.assign({}, mon.boosts),
		volatiles,
		timesAttacked: mon.timesAttacked,
		hurtThisTurn: mon.hurtThisTurn,
		moveThisTurnResult: mon.moveThisTurnResult,
	};
}

function restoreMonState(saved) {
	const mon = saved.mon;
	mon.hp = saved.hp;
	mon.fainted = saved.fainted;
	mon.item = saved.item;
	mon.itemState = Object.assign({}, saved.itemState);
	mon.lastItem = saved.lastItem;
	mon.usedItemThisTurn = saved.usedItemThisTurn;
	mon.ateBerry = saved.ateBerry;
	mon.status = saved.status;
	mon.statusState = Object.assign({}, saved.statusState);
	mon.ability = saved.ability;
	mon.abilityState = Object.assign({}, saved.abilityState);
	mon.boosts = Object.assign({}, saved.boosts);
	mon.timesAttacked = saved.timesAttacked;
	mon.hurtThisTurn = saved.hurtThisTurn;
	mon.moveThisTurnResult = saved.moveThisTurnResult;
	const volatiles = {};
	for (const [id, state] of Object.entries(saved.volatiles)) volatiles[id] = Object.assign({}, state);
	mon.volatiles = volatiles;
}

function captureBoard(battle) {
	const saved = [];
	for (const side of battle.sides) {
		for (const mon of side.pokemon) saved.push(captureMonState(mon));
	}
	return saved;
}

function restoreBoard(saved) {
	for (const entry of saved) restoreMonState(entry);
}

/**
 * The 16 published damage rolls of one connecting hit.
 *
 * The simulator's randomizer consumes exactly one `random(16)`, so forcing that
 * index walks the ladder. `willCrit` is pinned so a stray critical-hit roll
 * cannot land in the middle of it, and the board is restored before every roll so
 * consumable effects apply to each roll identically.
 */
function rollLadder(battle, attacker, target, moveName, options) {
	options = options || {};
	const saved = captureBoard(battle);
	const rolls = [];
	const originalRandom = battle.random;
	let basePowerUsed = null;
	try {
		for (let i = 0; i < ROLL_COUNT; i++) {
			restoreBoard(saved);
			battle.random = (m, n) => ((m === ROLL_COUNT && n === undefined) ? i : 0);
			const move = battle.dex.getActiveMove(moveName);
			move.willCrit = !!options.crit;
			if (options.spreadHit) move.spreadHit = true;
			if (typeof options.basePowerOverride === 'number') move.basePower = options.basePowerOverride;
			battle.activeMove = move;
			const damage = battle.actions.getDamage(attacker, target, move, true);
			if (basePowerUsed === null) basePowerUsed = move.basePower;
			rolls.push(typeof damage === 'number' ? damage : null);
		}
	} finally {
		battle.random = originalRandom;
		battle.activeMove = null;
		restoreBoard(saved);
		battle.log.length = 0;
	}
	return {rolls, basePower: basePowerUsed};
}

module.exports = {
	ROLL_COUNT,
	STAT_IDS,
	captureBoard,
	captureMonState,
	displayedPercent,
	hpFromPercent,
	restoreBoard,
	restoreMonState,
	rollLadder,
	zeroStats,
};
