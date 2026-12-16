const ignored = new Set(("t: uhtml uhtmlchange showteam poke teampreview player gametype gen tier rule " +
  "clearpoke teamsize start j l c inactive inactiveoff request debug").split(" "));
const stats = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
const statuses = new Set(["brn", "par", "slp", "frz", "psn", "tox"]);
const weather = new Set(["sunnyday", "raindance", "sandstorm", "hail", "snowscape", "snow",
  "desolateland", "primordialsea", "deltastream"]);
const guards = new Set(["protect", "detect", "wideguard", "quickguard", "spikyshield", "kingsshield",
  "banefulbunker", "silktrap", "burningbulwark", "maxguard"]);
const stateInfo = new WeakMap();
const turnEffects = new WeakMap();
const transformed = new WeakMap();
// Illusion's replace line can change the roster key without switching out.
const appearances = new WeakMap();
const idOf = value => (value ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");
const zeroBoosts = () => Object.fromEntries(stats.map(stat => [stat, 0]));
const newSide = () => ({ active: [null, null], conditions: {}, mons: {} });

function effect(text = "") {
  const name = text.replace(/^(?:item|ability|move|status|weather):\s*/i, "");
  return { id: idOf(name), name };
}

function source(text) {
  if (!text) return null;
  const { id, name } = effect(text);
  const prefix = /^(item|ability|move|status|weather):/i.exec(text);
  const kind = prefix ? prefix[1].toLowerCase() :
    statuses.has(id) ? "status" : weather.has(id) ? "weather" : "other";
  return { kind, id, name };
}

function identify(state, text = "") {
  const match = /^(p[12])([ab])?(?::\s*(r[0-5]))?$/.exec(text.trim());
  if (!match) return null;
  const [, side, letter, rosterId] = match;
  const slot = letter ? (letter === "a" ? 0 : 1) : null;
  const key = rosterId ? side + ":" + rosterId : state.sides[side].active[slot];
  if (!key) return null;
  return { key, side, slot: slot ?? state.sides[side].mons[key]?.slot ?? null };
}

function setSpecies(mon, details) {
  mon.species = details.split(",")[0].trim();
  mon.speciesId = idOf(mon.species);
}

function setHealth(mon, condition) {
  const [fraction, status = ""] = condition.trim().split(/\s+/);
  const [hp, maxHp] = fraction.split("/");
  mon.hp = Number(hp);
  if (maxHp) mon.maxHp = Number(maxHp);
  mon.fainted = status === "fnt" || mon.hp === 0;
  mon.status = statuses.has(status) ? status : "";
  return { hp: mon.hp, maxHp: mon.maxHp };
}

function makeMon(state, side, rosterId, entry = {}, known = false) {
  const key = side + ":" + rosterId;
  const mon = {
    key, side, slot: null, rosterId, species: entry.species ?? "", speciesId: entry.species_id ?? idOf(entry.species),
    hp: null, maxHp: null, hpIsPercent: side !== stateInfo.get(state).mySide,
    status: "", fainted: false, boosts: zeroBoosts(), volatiles: {}, megaEvolved: false,
    revealed: {
      itemId: known ? entry.item_id ?? null : null, itemGone: false,
      abilityId: known ? entry.ability_id ?? null : null, moveIds: known ? [...(entry.move_ids ?? [])] : [],
    },
  };
  if (known && entry.mega) stateInfo.get(state).mega.set(key, entry.mega.species_id);
  if (entry.condition && !mon.hpIsPercent) setHealth(mon, entry.condition);
  state.sides[side].mons[key] = mon;
  return mon;
}

export function createBattleState({ mySide = "p1", myTeam = [], opponentSheet = [], sheetMode = "ots" } = {}) {
  const state = { turn: 0, ended: false, winner: null, field: { weather: null, terrain: null, pseudo: {} },
    sides: { p1: newSide(), p2: newSide() } };
  stateInfo.set(state, { mySide, mega: new Map(), players: new Map([["p1", "p1"], ["p2", "p2"]]) });
  const foe = mySide === "p1" ? "p2" : "p1";
  myTeam.forEach((entry, i) => makeMon(state, mySide, entry.roster_id ?? "r" + i, entry, true));
  opponentSheet.forEach((entry, i) => makeMon(state, foe, entry.roster_id ?? "r" + i, entry, sheetMode === "ots"));
  return state;
}

function switchIn(state, mon, slot) {
  const side = state.sides[mon.side];
  const previous = side.mons[side.active[slot]];
  if (previous) {
    previous.slot = null;
    previous.boosts = zeroBoosts();
    previous.volatiles = {};
    turnEffects.delete(previous);
    appearances.delete(previous);
    if (transformed.has(previous)) {
      setSpecies(previous, transformed.get(previous));
      transformed.delete(previous);
    }
  }
  if (mon.slot !== null) side.active[mon.slot] = null;
  appearances.set(mon, { before: structuredClone(mon), moves: new Set(), item: false, ability: false });
  side.active[slot] = mon.key;
  mon.slot = slot;
}

function remember(mon, kind, id) {
  if (!mon || !id) return;
  const appearance = appearances.get(mon);
  if (appearance) {
    if (kind === "move") appearance.moves.add(id);
    if (kind === "ability" || kind === "item") appearance[kind] = true;
  }
  if (kind === "ability") mon.revealed.abilityId = id;
  if (kind === "item") {
    if (mon.revealed.itemId !== id) mon.revealed.itemGone = false;
    mon.revealed.itemId = id;
  }
  if (kind === "move" && !mon.revealed.moveIds.includes(id)) mon.revealed.moveIds.push(id);
}

function replaceAppearance(state, mon, slot) {
  const side = state.sides[mon.side];
  const disguise = side.mons[side.active[slot]];
  if (!disguise) return switchIn(state, mon, slot);
  if (disguise === mon) return;
  const appearance = appearances.get(disguise);
  for (const field of ["hp", "maxHp", "status", "fainted", "boosts", "volatiles"]) mon[field] = disguise[field];
  if (appearance) {
    for (const id of appearance.moves) remember(mon, "move", id);
    if (appearance.item) {
      remember(mon, "item", disguise.revealed.itemId);
      mon.revealed.itemGone = disguise.revealed.itemGone;
    }
    if (appearance.ability) remember(mon, "ability", disguise.revealed.abilityId);
    Object.assign(disguise, appearance.before);
    appearances.delete(disguise);
  }
  if (turnEffects.has(disguise)) turnEffects.set(mon, turnEffects.get(disguise));
  turnEffects.delete(disguise);
  disguise.slot = null;
  mon.slot = slot;
  side.active[slot] = mon.key;
}

export function applyLine(state, line) {
  const [, command, ...fields] = line.split("|");
  if (command === "player") stateInfo.get(state).players.set(fields[1], fields[0]);
  if (!line.trim() || line === "|" || ignored.has(command)) return [];
  const args = [];
  const tags = new Map();
  for (const field of fields) {
    const tag = /^\[([^\]]+)\]\s*(.*)$/.exec(field);
    if (tag) tags.set(tag[1], tag[2]);
    else args.push(field);
  }
  const [a, b, c] = args;
  const actor = identify(state, a);
  const side = actor && state.sides[actor.side];
  const mon = actor && (side.mons[actor.key] ?? makeMon(state, actor.side, actor.key.split(":")[1]));
  const from = source(tags.get("from"));
  const of = identify(state, tags.get("of"));
  if (from && (from.kind === "ability" || from.kind === "item")) {
    remember(of ? state.sides[of.side].mons[of.key] : mon, from.kind, from.id);
  }
  const event = (kind, extra) => [{ kind, line, ...actor, ...extra }];

  switch (command) {
    case "turn":
      state.turn = Number(a);
      for (const team of Object.values(state.sides)) {
        for (const key of team.active) {
          const active = team.mons[key];
          for (const id of turnEffects.get(active) ?? []) delete active.volatiles[id];
          turnEffects.delete(active);
        }
      }
      return event("turn", { turn: state.turn });
    case "switch": case "drag": case "replace": {
      if (command === "replace") replaceAppearance(state, mon, actor.slot);
      else switchIn(state, mon, actor.slot);
      setSpecies(mon, b);
      if (c) setHealth(mon, c);
      return event("switch", { speciesId: mon.speciesId, hp: mon.hp, maxHp: mon.maxHp, cause: command });
    }
    case "move": {
      const moveId = idOf(b);
      remember(mon, "move", moveId);
      const spread = tags.has("spread");
      const targets = (spread ? tags.get("spread").split(",") : [c])
        .map(value => identify(state, value)).filter(Boolean);
      return event("move", { moveId, moveName: b, targets, spread, miss: tags.has("miss"), still: tags.has("still"), from });
    }
    case "-damage": case "-heal": {
      const before = mon.hp;
      const health = setHealth(mon, b);
      return event(command.slice(1), { ...health, delta: before === null ? null : mon.hp - before, from, of });
    }
    case "-sethp": {
      const events = [];
      for (let i = 0; i + 1 < args.length; i += 2) {
        const target = identify(state, args[i]);
        const health = setHealth(state.sides[target.side].mons[target.key], args[i + 1]);
        events.push({ kind: "sethp", line, ...target, ...health });
      }
      return events;
    }
    case "faint":
      if (mon.volatiles.commanded) {
        const partner = side.mons[side.active[1 - actor.slot]];
        if (partner) delete partner.volatiles.commanding;
      }
      Object.assign(mon, { hp: 0, fainted: true, status: "" });
      return event("faint");
    case "-status": case "-curestatus":
      mon.status = command === "-status" ? b : "";
      return command === "-status" ? event("status", { status: b, from }) : event("curestatus", { status: b });
    case "-boost": case "-unboost": {
      const amount = Number(c) * (command === "-boost" ? 1 : -1);
      mon.boosts[b] = Math.max(-6, Math.min(6, mon.boosts[b] + amount));
      return event("boost", { stat: b, amount });
    }
    case "-setboost":
      mon.boosts[b] = Number(c);
      return event("setboost", { stat: b, value: Number(c) });
    case "-clearboost":
      mon.boosts = zeroBoosts();
      return event("clearboost");
    case "-clearnegativeboost":
      for (const stat of stats) mon.boosts[stat] = Math.max(0, mon.boosts[stat]);
      return event("unknown");
    case "-clearallboost":
      for (const team of Object.values(state.sides)) {
        for (const key of team.active) if (key) team.mons[key].boosts = zeroBoosts();
      }
      return event("clearallboost");
    case "-weather": {
      const id = a === "none" ? null : idOf(a);
      state.field.weather = id ? { id, name: a } : null;
      return event("weather", { id, name: a, upkeep: tags.has("upkeep"), from });
    }
    case "-fieldstart": case "-fieldend": {
      const { id, name } = effect(a);
      const start = command === "-fieldstart";
      if (id.endsWith("terrain")) {
        if (start) state.field.terrain = { id, name };
        else if (state.field.terrain?.id === id) state.field.terrain = null;
      } else if (start) state.field.pseudo[id] = { name };
      else delete state.field.pseudo[id];
      return start ? event("fieldstart", { id, name, from }) : event("fieldend", { id, name });
    }
    case "-sidestart": case "-sideend": {
      const sideId = a.slice(0, 2);
      const { id, name } = effect(b);
      const conditions = state.sides[sideId].conditions;
      if (command === "-sidestart") conditions[id] = { name };
      else delete conditions[id];
      return event(command.slice(1), { side: sideId, id, name });
    }
    case "-start": case "-end": case "-singleturn": {
      const { id, name } = effect(b);
      if (command === "-end") delete mon.volatiles[id];
      else mon.volatiles[id] = true;
      if (command === "-singleturn") {
        if (!turnEffects.has(mon)) turnEffects.set(mon, new Set());
        turnEffects.get(mon).add(id);
      }
      return event(command.slice(1), command === "-start" ? { id, name, from } : { id, name });
    }
    case "detailschange": case "-formechange":
      setSpecies(mon, b);
      if (/-Mega(?:-|$)/i.test(mon.species)) mon.megaEvolved = true;
      return event("formechange", { speciesId: mon.speciesId });
    case "-mega": {
      const stoneId = idOf(c);
      if (!mon.megaEvolved) {
        const suffix = /\s([XYZ])$/i.exec(c ?? "")?.[1]?.toUpperCase();
        setSpecies(mon, b + "-Mega" + (suffix ? "-" + suffix : ""));
        mon.speciesId = stateInfo.get(state).mega.get(mon.key) ?? mon.speciesId;
      }
      mon.megaEvolved = true;
      remember(mon, "item", stoneId);
      return event("mega", { stoneId, speciesId: mon.speciesId });
    }
    case "-item": case "-enditem": {
      const itemId = idOf(b);
      remember(mon, "item", itemId);
      mon.revealed.itemGone = command === "-enditem";
      return mon.revealed.itemGone ? event("enditem", { itemId, eaten: tags.has("eat"), from }) :
        event("item", { itemId, from });
    }
    case "-ability":
      remember(mon, "ability", idOf(b));
      return event("ability", { abilityId: idOf(b), from });
    case "-activate": {
      const activated = source(b ?? a);
      if (activated?.kind === "ability" || activated?.kind === "item") remember(mon, activated.kind, activated.id);
      if (activated?.id === "commander" && mon && of) {
        mon.volatiles.commanding = true;
        state.sides[of.side].mons[of.key].volatiles.commanded = true;
      }
      const events = event("activate", { ...effect(b ?? a), of });
      if (guards.has(activated?.id)) events.push(...event("protect", { target: actor }));
      return events;
    }
    case "-supereffective": case "-resisted": case "-crit": case "-notarget":
      return event(command.slice(1));
    case "-immune": return event("immune", { from });
    case "-miss": return event("miss", { target: identify(state, b) });
    case "-fail": return event("fail", { reason: args.slice(1).join("|") || null });
    case "-hitcount": return event("hitcount", { count: Number(b) });
    case "-block": {
      const blocked = source(b);
      if (blocked?.kind === "ability" || blocked?.kind === "item") {
        remember(of ? state.sides[of.side].mons[of.key] : mon, blocked.kind, blocked.id);
      }
      return event("block", { id: effect(b).id });
    }
    case "cant": return event("cant", { reason: b, moveId: c ? idOf(c) : null });
    case "-prepare": return event("prepare", { moveId: idOf(b) });
    case "-transform": {
      const target = identify(state, b);
      const copy = state.sides[target.side].mons[target.key];
      if (!transformed.has(mon)) transformed.set(mon, mon.species);
      setSpecies(mon, copy.species);
      mon.boosts = { ...copy.boosts };
      return event("transform", { targetKey: target.key, target });
    }
    case "swap": {
      const toSlot = identify(state, b)?.slot ?? Number(b);
      const other = side.mons[side.active[toSlot]];
      side.active[actor.slot] = other?.key ?? null;
      if (other) other.slot = actor.slot;
      side.active[toSlot] = mon.key;
      mon.slot = toSlot;
      return event("swap", { toSlot });
    }
    case "win": case "tie":
      state.ended = true;
      state.winner = command === "tie" ? "tie" : stateInfo.get(state).players.get(a) ?? null;
      return command === "tie" ? event("tie") : event("win", { winner: state.winner });
    case "message": case "-message": return event("message", { text: fields.join("|") });
    case "upkeep": return event("upkeep");
    default: return event("unknown");
  }
}

export function applyLines(state, lines) {
  return lines.flatMap(line => applyLine(state, line));
}
