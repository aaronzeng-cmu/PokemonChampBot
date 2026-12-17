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
		types: [...mon.types],
		addedType: mon.addedType,
		knownType: mon.knownType,
		apparentType: mon.apparentType,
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
	mon.types = [...saved.types];
	mon.addedType = saved.addedType;
	mon.knownType = saved.knownType;
	mon.apparentType = saved.apparentType;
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
 * Apply the same type/move modifiers `useMoveInner` runs before `getDamage`.
 *
 * `getDamage` itself never fires ModifyType / ModifyMove. Without this, Aerilate,
 * Pixilate, Weather Ball, Liquid Voice and the rest leave the move as published.
 */
function prepareCalcMove(battle, attacker, target, moveName, options) {
	options = options || {};
	const move = battle.dex.getActiveMove(moveName);
	move.willCrit = !!options.crit;
	if (options.spreadHit) move.spreadHit = true;
	if (typeof options.basePowerOverride === 'number') move.basePower = options.basePowerOverride;
	if (typeof battle.setActiveMove === 'function') {
		battle.setActiveMove(move, attacker, target);
	} else {
		battle.activeMove = move;
	}
	battle.singleEvent('ModifyType', move, null, attacker, target, move, move);
	battle.singleEvent('ModifyMove', move, null, attacker, target, move, move);
	let resolved = battle.runEvent('ModifyType', attacker, target, move, move);
	if (!resolved || typeof resolved !== 'object') resolved = move;
	resolved = battle.runEvent('ModifyMove', attacker, target, resolved, resolved);
	if (!resolved || typeof resolved !== 'object') resolved = move;
	if (options.spreadHit) resolved.spreadHit = true;
	battle.activeMove = resolved;
	// Direct getDamage skips the move's PrepareHit phase. Libero/Protean change
	// the user's type there, before STAB is evaluated, once per switch-in.
	if (attacker.ability === 'libero' || attacker.ability === 'protean') {
		battle.runEvent('PrepareHit', attacker, target, resolved);
	}
	return resolved;
}

function reportedBasePower(battle, attacker, target, move) {
	if (typeof move.basePowerCallback === 'function') {
		try {
			const dynamic = move.basePowerCallback.call(battle, attacker, target, move);
			if (typeof dynamic === 'number' && Number.isFinite(dynamic)) return dynamic;
		} catch (err) {
			// A callback that cannot run off-turn keeps the published power.
		}
	}
	return move.basePower;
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
	let moveType = null;
	try {
		for (let i = 0; i < ROLL_COUNT; i++) {
			restoreBoard(saved);
			battle.random = (m, n) => ((m === ROLL_COUNT && n === undefined) ? i : 0);
			const move = prepareCalcMove(battle, attacker, target, moveName, options);
			if (moveType === null) moveType = move.type;
			if (basePowerUsed === null) basePowerUsed = reportedBasePower(battle, attacker, target, move);
			const damage = battle.actions.getDamage(attacker, target, move, true);
			rolls.push(typeof damage === 'number' ? damage : null);
		}
	} finally {
		battle.random = originalRandom;
		battle.activeMove = null;
		restoreBoard(saved);
		battle.log.length = 0;
	}
	return {rolls, basePower: basePowerUsed, moveType};
}

/*
 * Callers (src/battle_helper/engine/client.py, scripts/refresh_battle_helper_data.py)
 * always pass the pinned engine and the CURRENT_REGULATION format, so neither has
 * a default here that could silently target another regulation.
 */
function requiredArg(args, key, script) {
	const value = args[key];
	if (!value) throw new Error(`${script}: --${key} is required`);
	return value;
}

/*
 * Commit of a Showdown build. A checkout answers with git HEAD; the vendored pin
 * (vendor/showdown-engine/node_modules/pokemon-showdown) is not a git checkout and
 * sits inside this repository, so `git -C` there would report the wrong repo.
 * npm records the resolved commit of the git dependency in .package-lock.json.
 */
function showdownCommit(showdownDir) {
	const fs = require('fs');
	const path = require('path');
	if (fs.existsSync(path.join(showdownDir, '.git'))) {
		try {
			const {execFileSync} = require('child_process');
			return execFileSync('git', ['-C', showdownDir, 'rev-parse', 'HEAD'], {
				encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'],
			}).trim();
		} catch (err) {
			return null;
		}
	}
	try {
		const lock = JSON.parse(fs.readFileSync(path.join(showdownDir, '..', '.package-lock.json'), 'utf8'));
		const resolved = lock.packages['node_modules/pokemon-showdown'].resolved;
		const commit = String(resolved).split('#').pop();
		return /^[0-9a-f]{40}$/.test(commit) ? commit : null;
	} catch (err) {
		return null;
	}
}

module.exports = {
	ROLL_COUNT,
	STAT_IDS,
	captureBoard,
	captureMonState,
	displayedPercent,
	hpFromPercent,
	prepareCalcMove,
	restoreBoard,
	requiredArg,
	restoreMonState,
	rollLadder,
	showdownCommit,
	zeroStats,
};
