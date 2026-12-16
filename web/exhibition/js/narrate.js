// Turns protocol events (from protocol.js) into playback beats: narration text (HTML with side-coloured
// names), visual effects, and a duration. Pure apart from reading the battle state it is given.
import { t, gameName, getLang, moveInfo, toId } from "./i18n.js";
import { esc } from "./ui.js";
import { typeColor } from "./emblem.js";

const TERRAINS = new Set(["grassyterrain", "electricterrain", "psychicterrain", "mistyterrain"]);
const GUARDS = new Set(["wideguard", "quickguard", "matblock", "craftyshield"]);
const PROTECTS = new Set(["protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap", "burningbulwark", "maxguard", "endure"]);
const VOLATILE_TEXT = { substitute: "n_substitute", taunt: "n_taunt", encore: "n_encore", confusion: "n_confusion" };
const CANT_TEXT = { flinch: "n_cant_flinch", par: "n_cant_par", slp: "n_cant_slp", frz: "n_cant_frz", recharge: "n_cant_recharge" };
const STATUSES = new Set(["brn", "par", "slp", "frz", "psn", "tox"]);

/** English sentences start with a capital even when they begin with "the opposing …". */
function cap(html) {
  if (getLang() !== "en") return html;
  return html.replace(/^((?:\s|<[^>]+>)*)([a-z])/, (_, pre, ch) => pre + ch.toUpperCase());
}

export function createNarrator({ getState, mySide = "p1" }) {
  const pending = new Map(); // target key -> Set("super"|"resist"|"crit")
  let lastMove = null;       // { key, moveId, spread }
  let lastAte = null;        // "key|itemId" of a berry just eaten

  const side = (key) => String(key || "").split(":")[0];
  const isMine = (key) => side(key) === mySide;
  const monOf = (key) => {
    const st = getState();
    const s = st && st.sides && st.sides[side(key)];
    return s && s.mons ? s.mons[key] : null;
  };
  const speciesName = (m) => (m ? gameName("species", m.speciesId, m.species) : "?");
  const baseName = (m) => {
    if (!m) return "?";
    const base = String(m.species || "").split("-Mega")[0];
    return gameName("species", toId(base), base);
  };
  /** Name as HTML: own Pokémon plain, the bot's as "the opposing X", both side-coloured. */
  const who = (key, nameFn = speciesName) => {
    const m = monOf(key);
    const name = esc(nameFn(m));
    return isMine(key)
      ? `<span class="mention-you">${name}</span>`
      : `<span class="mention-foe">${esc(t("n_foe", { mon: "\u0000" })).replace("\u0000", name)}</span>`;
  };
  /** Side-coloured name without "the opposing" (for lines that already say "the bot …"). */
  const plain = (key) => `<span class="mention-${isMine(key) ? "you" : "foe"}">${esc(speciesName(monOf(key)))}</span>`;
  const moveName = (id, fallback) => esc(gameName("moves", id, fallback));
  const say = (key, vars, extra = {}) => ({ text: cap(t(key, vars)), ...extra });
  const sideWord = (s) => (s === mySide ? t("n_sideYours") : t("n_sideTheirs"));

  function flushPending(key) {
    const out = [];
    const set = pending.get(key);
    if (!set) return out;
    const spread = lastMove && lastMove.spread;
    if (set.has("crit")) out.push(say(spread ? "n_critOn" : "n_crit", { mon: who(key) }, { strong: true, dur: 800 }));
    if (set.has("super")) out.push(say(spread ? "n_superOn" : "n_super", { mon: who(key) }, { strong: true, dur: 850 }));
    if (set.has("resist")) out.push(say(spread ? "n_notveryOn" : "n_notvery", { mon: who(key) }, { dur: 800 }));
    pending.delete(key);
    return out;
  }
  function flushAll() {
    const out = [];
    for (const k of [...pending.keys()]) out.push(...flushPending(k));
    return out;
  }

  /**
   * @param ev   event from protocol.js
   * @param prev { active: {p1:[key,key], p2:[key,key]}, fainted: Set<key>, species: Map<key, {species, speciesId}> }
   *             snapshot taken before the line was applied
   * @returns beats: { text?, strong?, fx?: [...], dur?, update?: bool (sync stage first; default true), turn? }
   */
  const ofKey = (ev) => (ev.of && typeof ev.of === "object" ? ev.of.key : ev.of) || null;
  function beats(ev, prev) {
    const k = ev.key;
    switch (ev.kind) {
      case "turn":
        lastMove = null;
        return [...flushAll(), { turn: ev.turn, dur: 0 }];
      case "upkeep":
        return flushAll();
      case "switch": {
        const s = side(k);
        const out = [];
        const before = prev && prev.active[s] ? prev.active[s][ev.slot] : null;
        if (ev.cause === "replace") {
          const old = prev && prev.species.get(k);
          const oldName = old ? gameName("species", old.speciesId, old.species) : "?";
          const label = isMine(k) ? `<span class="mention-you">${esc(oldName)}</span>`
            : `<span class="mention-foe">${esc(t("n_foe", { mon: "\u0000" })).replace("\u0000", esc(oldName))}</span>`;
          return [say("n_illusionEnd", { mon: label }, { fx: [{ kind: "enter", key: k }] })];
        }
        if (before && before !== k && !(prev.fainted && prev.fainted.has(before)) && ev.cause === "switch") {
          const prevMon = prev.species.get(before);
          const prevName = esc(prevMon ? gameName("species", prevMon.speciesId, prevMon.species) : "?");
          out.push(isMine(k)
            ? say("n_withdraw", { mon: `<span class="mention-you">${prevName}</span>` }, { update: false, fx: [{ kind: "leave", side: s, slot: ev.slot }], dur: 700 })
            : say("n_botWithdrew", { mon: `<span class="mention-foe">${prevName}</span>` }, { update: false, fx: [{ kind: "leave", side: s, slot: ev.slot }], dur: 700 }));
        }
        if (ev.cause === "drag") out.push(say("n_drag", { mon: who(k) }, { fx: [{ kind: "enter", key: k }] }));
        else out.push(isMine(k)
          ? say("n_youSentOne", { mon: who(k) }, { fx: [{ kind: "enter", key: k }], sfx: "switch" })
          : say("n_botSentOne", { mon: plain(k) }, { fx: [{ kind: "enter", key: k }], sfx: "switch" }));
        return out;
      }
      case "move": {
        const out = flushAll();
        const info = moveInfo(ev.moveId);
        const targets = (ev.targets || []).map((x) => x.key).filter(Boolean);
        lastMove = { key: k, moveId: ev.moveId, spread: !!ev.spread || targets.length > 1 };
        const damaging = info && info.category !== "Status";
        const fx = [{ kind: "lunge", key: k }];
        if (damaging && !ev.still && targets.length) fx.push({ kind: "streak", from: k, to: targets, color: typeColor(info.type) });
        out.push(say("n_used", { user: who(k), move: moveName(ev.moveId, ev.moveName) }, { fx, dur: 850, sfx: "move" }));
        return out;
      }
      case "supereffective":
      case "resisted":
      case "crit": {
        const set = pending.get(k) || new Set();
        set.add(ev.kind === "supereffective" ? "super" : ev.kind === "resisted" ? "resist" : "crit");
        pending.set(k, set);
        return [];
      }
      case "damage": {
        const mine = isMine(k);
        const amount = Math.abs(Number(ev.delta) || 0);
        const label = amount ? (mine ? `-${amount}` : `-${amount}%`) : "";
        const set = pending.get(k);
        const cls = set && set.has("super") ? "super" : set && set.has("crit") ? "crit" : set && set.has("resist") ? "resist" : "dmg";
        const fx = [{ kind: "hit", key: k }];
        if (label) fx.push({ kind: "callout", key: k, text: cls === "super" ? `${label} ×2` : label, cls });
        const from = ev.from;
        if (!from) return [{ fx, dur: 650, sfx: cls === "super" ? "super" : "hit" }, ...flushPending(k)];
        const id = from.id || "";
        let line = null;
        if (from.kind === "weather" || id === "sandstorm" || id === "hail") line = say("n_dmgWeather", { mon: who(k), weather: moveName(id, from.name) });
        else if (from.kind === "item") line = ofKey(ev) && ofKey(ev) !== k
          ? say("n_dmgItemOf", { mon: who(k), of: who(ofKey(ev)), item: esc(gameName("items", id, from.name)) })
          : say("n_dmgItem", { mon: who(k), item: esc(gameName("items", id, from.name)) });
        else if (from.kind === "ability" && ofKey(ev) && ofKey(ev) !== k) line = say("n_dmgAbilityOf", { mon: who(k), of: who(ofKey(ev)), ability: esc(gameName("abilities", id, from.name)) });
        else if (from.kind === "status" || id === "brn" || id === "psn" || id === "tox") line = say(id === "brn" ? "n_dmgBrn" : "n_dmgPsn", { mon: who(k) });
        else if (id === "recoil") line = say("n_dmgRecoil", { mon: who(k) });
        return line ? [{ ...line, fx, dur: 900 }] : [{ fx, dur: 600 }];
      }
      case "heal": {
        const amount = Math.abs(Number(ev.delta) || 0);
        const fx = amount ? [{ kind: "callout", key: k, text: isMine(k) ? `+${amount}` : `+${amount}%`, cls: "heal" }] : [];
        const from = ev.from;
        const id = (from && from.id) || "";
        if (from && from.kind === "item") {
          if (lastAte === `${k}|${id}`) { lastAte = null; return [{ fx, dur: 600 }]; }
          return [say("n_healItem", { mon: who(k), item: esc(gameName("items", id, from.name)) }, { fx, sfx: "heal" })];
        }
        if (from && TERRAINS.has(id)) return [say("n_healField", { mon: who(k), field: moveName(id, from.name) }, { fx })];
        if (from && from.kind === "ability") return [say("n_healAbility", { mon: who(k), ability: esc(gameName("abilities", id, from.name)) }, { fx })];
        return [say("n_heal", { mon: who(k) }, { fx, sfx: "heal" })];
      }
      case "sethp":
        return [{ dur: 500 }];
      case "faint":
        return [...flushPending(k), say("n_faint", { mon: who(k) }, { strong: true, fx: [{ kind: "faint", key: k }], dur: 1100, sfx: "faint" })];
      case "status":
        if (!STATUSES.has(ev.status)) return []; // only known statuses reach the text box
        return [say(`n_status_${ev.status}`, { mon: who(k) }, { strong: true, fx: [{ kind: "hit", key: k }] })];
      case "curestatus":
        return [say("n_cure", { mon: who(k) })];
      case "boost": {
        const amt = Number(ev.amount) || 0;
        const stat = esc(t(`stat_${ev.stat}`));
        if (amt === 0) return [say("n_boostMax", { mon: who(k), stat })];
        const key = amt > 0 ? `n_boost${Math.min(3, amt)}` : `n_unboost${Math.min(3, -amt)}`;
        return [say(key, { mon: who(k), stat }, { fx: [{ kind: amt > 0 ? "statup" : "statdown", key: k }], sfx: amt > 0 ? "up" : "down" })];
      }
      case "clearboost":
        return [say("n_clearboost", { mon: who(k) })];
      case "setboost":
      case "clearallboost":
        return [{ dur: 300 }];
      case "weather": {
        const out = [];
        if (ev.from && ev.from.kind === "ability" && ofKey(ev)) out.push({ fx: [{ kind: "banner", key: ofKey(ev), text: gameName("abilities", ev.from.id, ev.from.name) }], dur: 0 });
        if (ev.upkeep) return [];
        if (!ev.id) return [...out, say("n_weatherEnd", {})];
        const specific = `n_weather_${ev.id === "snowscape" ? "snow" : ev.id}`;
        const s = t(specific);
        out.push(s !== specific ? { text: cap(s), dur: 1000 } : say("n_weather", { weather: moveName(ev.id, ev.name) }, { dur: 1000 }));
        return out;
      }
      case "fieldstart": {
        const out = [];
        if (ev.from && ev.from.kind === "ability" && ofKey(ev)) out.push({ fx: [{ kind: "banner", key: ofKey(ev), text: gameName("abilities", ev.from.id, ev.from.name) }], dur: 0 });
        out.push(ev.id === "trickroom" ? say("n_trickroomStart", {}, { dur: 1000 }) : say("n_terrainStart", { field: moveName(ev.id, ev.name) }, { dur: 1000 }));
        return out;
      }
      case "fieldend":
        return [ev.id === "trickroom" ? say("n_trickroomEnd", {}) : say("n_fieldEnd", { field: moveName(ev.id, ev.name) })];
      case "sidestart": {
        const mine = ev.side === mySide;
        if (ev.id === "tailwind") return [say(mine ? "n_tailwindYou" : "n_tailwindFoe", {}, { dur: 1000 })];
        return [say(mine ? "n_sideStartYou" : "n_sideStartFoe", { condition: moveName(ev.id, ev.name) })];
      }
      case "sideend":
        return [say(ev.side === mySide ? "n_sideEndYou" : "n_sideEndFoe", { condition: moveName(ev.id, ev.name) })];
      case "singleturn": {
        if (PROTECTS.has(ev.id)) return [say("n_protectStart", { mon: who(k) }, { fx: [{ kind: "shield", key: k }] })];
        if (GUARDS.has(ev.id)) return [say("n_guardStart", { move: moveName(ev.id, ev.name), side: esc(sideWord(side(k))) }, { fx: [{ kind: "shield", key: k }] })];
        return [];
      }
      case "protect":
      case "block":
        return [say("n_protectBlock", { mon: who(k) }, { fx: [{ kind: "shield", key: k }], sfx: "block" })];
      case "immune":
        return [say("n_none", { mon: who(k) })];
      case "miss":
        return [say("n_miss", { mon: who((ev.target && ev.target.key) || k) })];
      case "fail":
        return [say("n_fail", {})];
      case "notarget":
        return [say("n_notarget", {})];
      case "hitcount":
        return [say("n_hitcount", { n: ev.count })];
      case "cant":
        return [say(CANT_TEXT[ev.reason] || "n_cant", { mon: who(k) })];
      case "mega":
        return [say("n_mega", { mon: who(k, baseName), mega: esc(speciesName(monOf(k))) }, { strong: true, fx: [{ kind: "megaburst", key: k }], dur: 1300, sfx: "mega" })];
      case "formechange":
        if (/-Mega/.test((monOf(k) || {}).species || "")) return [{ dur: 0 }];
        return [say("n_formechange", { mon: who(k) }, { fx: [{ kind: "megaburst", key: k }] })];
      case "item":
        return [say("n_itemReveal", { mon: who(k), item: esc(gameName("items", ev.itemId)) })];
      case "enditem": {
        const item = esc(gameName("items", ev.itemId));
        if (ev.eaten) { lastAte = `${k}|${ev.itemId}`; return [say("n_ateItem", { mon: who(k), item })]; }
        if (ev.from && ev.from.id === "knockoff" && ofKey(ev)) return [say("n_knockedOff", { mon: who(k), of: who(ofKey(ev)), item })];
        return [say("n_itemGone", { mon: who(k), item })];
      }
      case "ability":
        return [say("n_ability", { mon: who(k), ability: esc(gameName("abilities", ev.abilityId)) }, { fx: [{ kind: "banner", key: k, text: gameName("abilities", ev.abilityId) }] })];
      case "activate":
        if (ev.id === "commander") return [say("n_commander", { mon: who(k), of: who(ofKey(ev)) }, { fx: [{ kind: "leave", key: k }] })];
        return [];
      case "start": {
        const tk = VOLATILE_TEXT[ev.id];
        return tk ? [say(tk, { mon: who(k) })] : [];
      }
      case "end":
        return ev.id === "substitute" ? [say("n_substituteEnd", { mon: who(k) })] : [];
      case "transform":
        return [say("n_transform", { mon: who(k), target: who(ev.targetKey) })];
      case "prepare":
        return [say("n_prepare", { mon: who(k) })];
      case "swap":
        return [{ dur: 500 }];
      case "win":
        return [...flushAll(), say(ev.winner === mySide ? "n_youWin" : "n_botWin", {}, { strong: true, dur: 1200, sfx: ev.winner === mySide ? "win" : "lose" })];
      case "tie":
        return [...flushAll(), say("n_tie", {}, { strong: true, dur: 1200 })];
      default:
        return [];
    }
  }
  return { beats, flushAll };
}
