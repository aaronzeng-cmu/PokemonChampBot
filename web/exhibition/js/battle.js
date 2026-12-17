// Battle screen: stage, command deck, side panel, result. Driven by the server's battle state, the
// protocol parser (protocol.js), the order composer (composer.js) and the playback director.
import { createBattleState, applyLine } from "./protocol.js";
import { createComposer } from "./composer.js";
import { effectiveness } from "./typechart.js";
import { createNarrator } from "./narrate.js";
import { createDirector, loadSpeed, saveSpeed, sfx } from "./director.js";
import { api, replayUrl } from "./api.js";
import { t, gameName, typeName, moveInfo, speciesInfo, getDex, getLang, toId } from "./i18n.js";
import { emblemSvg, typePill, monogram, typeColor } from "./emblem.js";
import { esc, $q, $$, toast, confirmDialog, shortcutsBlocked } from "./ui.js";

const MY = "p1";
const FOE = "p2";
const SIDE_NAME = { [MY]: "you", [FOE]: "foe" };
const INPUT_MODES = new Set(["move", "target", "switch", "confirm"]);
let R = null;

/* ================= mount / unmount ================= */
export function mountBattle(el, battle, ctx) {
  unmountBattle();
  R = {
    el, ctx, server: battle,
    view: createBattleState({ mySide: MY, myTeam: battle.human_team || [], opponentSheet: battle.opponent_sheet || [], sheetMode: battle.sheet_mode }),
    logCount: 0, log: [], mode: "idle", step: 0, comp: null, armed: false, pending: null,
    speed: loadSpeed(), lastSide: null, busy: false, locked: null, timers: [], conds: {}, tab: "log",
  };
  R.narrator = createNarrator({ getState: () => R.view, mySide: MY });
  buildDom();
  R.director = createDirector({
    textEl: R.$("text"),
    getSpeed: () => R.speed,
    onBeat, onLog,
    onPlaying: (on) => { R.$("textbox").classList.toggle("playing", on); R.$("skip").classList.toggle("hidden", !on); },
  });
  document.addEventListener("keydown", onKey);
  const lines = battle.public_log || [];
  const intro = ctx.consumeIntro ? ctx.consumeIntro() : false;
  if (intro) {
    R.mode = "playing";
    renderAll();
    R.director.play(beatStream(lines, true)).then(afterPlayback);
  } else {
    applyInstant(lines);
    afterPlayback();
  }
}
export function unmountBattle() {
  if (!R) return;
  clearTimers();
  document.removeEventListener("keydown", onKey);
  R.el.innerHTML = "";
  R = null;
}
export function rerenderBattle() {
  if (!R) return;
  R.$("text").innerHTML = idleText();
  renderAll();
  renderSide();
}

/* ================= DOM ================= */
function battlerHtml(sideName, slot) {
  return `<div class="battler ${sideName} s${slot} empty" id="bt-${sideName}-${slot}">
    <div class="plate"><div class="plate-top"><span class="plate-name"></span><span class="status-tag hidden"></span></div>
      <div class="hp"><i></i></div><div class="plate-hp tnum"></div><div class="plate-boosts"></div></div>
    <button class="token" type="button" data-act="token" data-side="${sideName}" data-slot="${slot}"><div class="em"></div></button>
  </div>`;
}
function speedHtml() {
  return `<div class="speed" role="group" aria-label="${esc(t("speed"))}">
    ${[1, 2, 0].map((v) => `<button type="button" data-speed="${v}" aria-pressed="${R.speed === v}">${v === 0 ? esc(t("instant")) : `${v}×`}</button>`).join("")}</div>`;
}
function buildDom() {
  R.el.innerHTML = `<div class="battle-layout">
    <div class="battle-main">
      <div class="battle-bar">
        <span class="turn-badge" data-r="turn"></span>
        <span class="pips you" data-r="pips-you"></span><span class="pips foe" data-r="pips-foe"></span>
        <span class="chip mode" data-r="chip-sheet"></span><span class="chip mode" data-r="chip-opp"></span>
        <span class="spacer"></span>
        <button class="btn ghost sm only-phone" type="button" data-act="open-side" data-r="open-side"></button>
        <button class="btn ghost sm danger" type="button" data-act="forfeit" data-r="forfeit"></button>
      </div>
      <div class="stage" data-r="stage">
        <div class="stage-bg"></div><div class="stage-weather" data-r="weather"></div>
        <div class="field-chips" data-r="chips"></div>
        <div class="platform foe"></div><div class="platform you"></div>
        ${battlerHtml("foe", 0)}${battlerHtml("foe", 1)}${battlerHtml("you", 0)}${battlerHtml("you", 1)}
        <svg class="streaks" data-r="streaks" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"></svg>
        <div class="textbox" data-r="textbox" data-act="advance">
          <p data-r="text" role="log" aria-live="polite"></p>
          <div class="textbox-tools" data-r="tools">${speedHtml()}<button class="skip-btn hidden" type="button" data-act="skip" data-r="skip"></button></div>
          <span class="advance-caret" aria-hidden="true"></span>
        </div>
        <div class="inspect hidden" data-r="inspect" role="dialog"></div>
        <div class="result-overlay hidden" data-r="result"></div>
      </div>
      <div class="deck" data-r="deck"></div>
    </div>
    <aside class="battle-side" data-r="side">
      <div class="side-head"><div class="chips" data-r="side-chips"></div><button class="btn ghost sm danger" type="button" data-act="forfeit" data-r="forfeit-side"></button><button class="icon-btn" type="button" data-act="close-side" aria-label="${esc(t("close"))}">✕</button></div>
      <div class="tabs" role="tablist">
        <button type="button" role="tab" data-tab="log" aria-selected="true"></button>
        <button type="button" role="tab" data-tab="teams" aria-selected="false"></button>
      </div>
      <div class="tab-panel" data-r="panel-log"></div>
      <div class="tab-panel hidden" data-r="panel-teams"></div>
    </aside>
  </div>`;
  R.$ = (name) => R.el.querySelector(`[data-r="${name}"]`);
  R.el.addEventListener("click", onClick);
}

/* ================= protocol stepping ================= */
function snapshot() {
  const s = R.view.sides;
  const species = new Map();
  const fainted = new Set();
  for (const side of [MY, FOE]) {
    for (const [key, m] of Object.entries(s[side].mons || {})) {
      species.set(key, { species: m.species, speciesId: m.speciesId });
      if (m.fainted) fainted.add(key);
    }
  }
  return { active: { [MY]: [...s[MY].active], [FOE]: [...s[FOE].active] }, fainted, species };
}
function stepLine(line) {
  const prev = snapshot();
  const events = applyLine(R.view, line);
  R.logCount += 1;
  for (const ev of events) trackConditions(ev);
  return events.flatMap((ev) => R.narrator.beats(ev, prev));
}
function trackConditions(ev) {
  const turn = R.view.turn || 0;
  if (ev.kind === "sidestart") R.conds[`${ev.side}:${ev.id}`] = turn;
  if (ev.kind === "fieldstart") R.conds[`field:${ev.id}`] = turn;
}
function* beatStream(lines, intro) {
  if (intro) yield { text: t("n_start"), strong: true, dur: 900 };
  for (const line of lines) yield* stepLine(line);
}
function applyInstant(lines) {
  for (const line of lines) {
    for (const beat of stepLine(line)) {
      if (beat.turn) R.log.push({ turn: beat.turn });
      if (beat.text) R.log.push({ html: beat.text, strong: beat.strong });
    }
  }
}

/* ================= director callbacks ================= */
function onBeat(beat, instant) {
  if (beat.turn) { R.log.push({ turn: beat.turn }); renderBar(); appendLog({ turn: beat.turn }); }
  if (beat.update !== false) renderStage(!instant);
  if (!instant && beat.fx) for (const fx of beat.fx) runFx(fx);
  if (!instant && beat.sfx) sfx(beat.sfx, R.ctx.soundOn());
  if (beat.update !== false) renderBar();
}
function onLog(beat) {
  const entry = { html: beat.text, strong: beat.strong };
  R.log.push(entry);
  appendLog(entry);
}

/* ================= helpers ================= */
const monsOf = (side) => R.view.sides[side].mons || {};
const activeKey = (side, slot) => R.view.sides[side].active[slot];
const monByKey = (key) => (key ? monsOf(key.split(":")[0])[key] : null);
const nameOf = (m) => (m ? gameName("species", m.speciesId, m.species) : "");
function infoFor(m) {
  const sp = m && speciesInfo(m.speciesId);
  return sp ? { types: sp.types, base_stats: sp.base_stats } : { types: (m && m.types) || ["Normal"] };
}
function emblemFor(m, opts = {}) {
  const name = nameOf(m);
  return emblemSvg(infoFor(m), { label: name, mono: monogram(name, m && m.species, getLang()), ...opts });
}
function teamEntry(m) {
  // the human_team entry for one of my Pokémon (by roster id), or the opponent sheet entry by species
  if (!m) return null;
  if (m.side === MY) return (R.server.human_team || []).find((x) => x.roster_id === m.rosterId) || null;
  const base = toId(String(m.species || "").split("-Mega")[0]);
  return (R.server.opponent_sheet || []).find((x) => x.species_id === m.speciesId || x.species_id === base || (x.mega && x.mega.species_id === m.speciesId)) || null;
}
function hpOf(m) {
  if (!m) return { pct: 0, text: "" };
  if (m.fainted) return { pct: 0, text: m.hpIsPercent ? "0%" : `0/${m.maxHp}` };
  const pct = m.hpIsPercent ? m.hp : (100 * m.hp) / Math.max(1, m.maxHp);
  return { pct: Math.max(0, Math.min(100, pct)), text: m.hpIsPercent ? `${Math.round(m.hp)}%` : `${m.hp}/${m.maxHp}` };
}
const hpClass = (p) => (p <= 25 ? "lo" : p <= 50 ? "mid" : "");
function battlerEl(key) {
  if (!key) return null;
  const side = key.split(":")[0];
  const slot = R.view.sides[side].active.indexOf(key);
  return slot < 0 ? null : R.el.querySelector(`#bt-${SIDE_NAME[side]}-${slot}`);
}
function clearTimers() { if (R) { R.timers.forEach(clearTimeout); R.timers = []; } }
function later(fn, ms) { const id = setTimeout(fn, ms); R.timers.push(id); return id; }
const phaseMode = () => (R.server.ui && R.server.ui.phase === "move" ? "move" : "switch");
const reqActive = (i) => { const req = R.server.ui && R.server.ui.active_request; return req && req.active ? req.active[i] : null; };
function reqPokemon(rosterId) {
  const list = R.lastSide || [];
  return list.find((p) => String(p.ident || "").split(": ")[1] === rosterId) || null;
}
function parseCond(cond) {
  const s = String(cond || "");
  if (/fnt/.test(s)) return { fainted: true, hp: 0, max: Number(s.split("/")[1]) || 0, status: "" };
  const [hpPart, status = ""] = s.split(" ");
  const [hp, max] = hpPart.split("/").map(Number);
  return { fainted: false, hp: hp || 0, max: max || 0, status };
}

/* ================= rendering ================= */
function renderAll() { renderBar(); renderStage(false); renderDeck(); }

function renderBar() {
  if (!R) return;
  R.$("turn").textContent = t("turn", { n: Math.max(1, R.view.turn || R.server.turn || 1) });
  const pips = (side, total) => {
    const down = Object.values(monsOf(side)).filter((m) => m.fainted).length;
    return Array.from({ length: total }, (_, i) => `<i class="${i < total - down ? "" : "out"}"></i>`).join("") + `<span class="sr-only">${t("left", { n: total - down })}</span>`;
  };
  R.$("pips-you").innerHTML = pips(MY, 4);
  R.$("pips-foe").innerHTML = pips(FOE, 4);
  R.$("pips-you").title = `${t("yourTeam")}: ${t("left", { n: 4 - Object.values(monsOf(MY)).filter((m) => m.fainted).length })}`;
  R.$("pips-foe").title = `${t("botTeam")}: ${t("left", { n: 4 - Object.values(monsOf(FOE)).filter((m) => m.fainted).length })}`;
  R.$("chip-sheet").textContent = R.ctx.sheetLabel;
  R.$("chip-opp").textContent = R.ctx.oppLabel;
  R.$("side-chips").innerHTML = `${speedHtml()}<span class="chip">${esc(R.ctx.sheetLabel)}</span><span class="chip">${esc(R.ctx.oppLabel)}</span>`;
  R.$("open-side").textContent = t("logAndTeams");
  R.$("forfeit").textContent = t("forfeit");
  // No forfeit while orders are in flight or a turn is playing: both responses would race into handleState.
  const canForfeit = R.server.status === "active" && !R.busy && !["waiting", "playing"].includes(R.mode);
  R.$("forfeit").classList.toggle("hidden", !canForfeit);
  R.$("forfeit-side").textContent = t("forfeit");
  R.$("forfeit-side").classList.toggle("hidden", !canForfeit);
  R.$("skip").textContent = t("skip");
  $$("[data-tab]", R.el).forEach((b) => { b.textContent = t(b.dataset.tab === "log" ? "log" : "teams"); b.setAttribute("aria-selected", String(b.dataset.tab === R.tab)); });
}

const ICON = {
  weather: '<svg viewBox="0 0 16 16"><path d="M4 11h8a3 3 0 0 0 0-6 4 4 0 0 0-7.6 1A2.5 2.5 0 0 0 4 11z"/></svg>',
  terrain: '<svg viewBox="0 0 16 16"><path d="M1 13h14M3 13c1-4 3-6 5-6s4 2 5 6"/></svg>',
  room: '<svg viewBox="0 0 16 16"><path d="M3 3h10v10H3zM3 3l10 10M13 3L3 13"/></svg>',
  side: '<svg viewBox="0 0 16 16"><path d="M8 1.5l5.5 2v4c0 3.5-2.5 6-5.5 7-3-1-5.5-3.5-5.5-7v-4z"/></svg>',
  wind: '<svg viewBox="0 0 16 16"><path d="M1 6h9a2 2 0 1 0-2-2M1 10h12a2 2 0 1 1-2 2"/></svg>',
};
const DURATION = { tailwind: 4, trickroom: 5 };
function renderStage(animate) {
  if (!R) return;
  for (const side of [MY, FOE]) for (const slot of [0, 1]) renderBattler(side, slot, animate);
  const f = R.view.field || {};
  R.$("weather").dataset.w = f.weather ? (f.weather.id === "snowscape" ? "snow" : f.weather.id) : "";
  R.$("stage").dataset.terrain = f.terrain ? f.terrain.id : "";
  R.$("stage").dataset.room = f.pseudo && f.pseudo.trickroom ? "trickroom" : "";
  const chips = [];
  const turn = R.view.turn || 0;
  const left = (id, start) => (DURATION[id] && start != null ? ` <span class="turns">${Math.max(1, DURATION[id] - (turn - start))}</span>` : "");
  if (f.weather) chips.push(`<span class="field-chip">${ICON.weather}${esc(gameName("moves", f.weather.id, f.weather.name))}</span>`);
  if (f.terrain) chips.push(`<span class="field-chip">${ICON.terrain}${esc(gameName("moves", f.terrain.id, f.terrain.name))}</span>`);
  for (const [id, c] of Object.entries(f.pseudo || {})) chips.push(`<span class="field-chip">${ICON.room}${esc(gameName("moves", id, c.name))}${left(id, R.conds[`field:${id}`])}</span>`);
  for (const side of [MY, FOE]) {
    for (const [id, c] of Object.entries(R.view.sides[side].conditions || {})) {
      chips.push(`<span class="field-chip ${SIDE_NAME[side]}">${id === "tailwind" ? ICON.wind : ICON.side}${esc(gameName("moves", id, c.name))}${left(id, R.conds[`${side}:${id}`])}</span>`);
    }
  }
  R.$("chips").innerHTML = chips.join("");
  applyTargetMarks();
}
function renderBattler(side, slot, animate) {
  const el = R.el.querySelector(`#bt-${SIDE_NAME[side]}-${slot}`);
  const key = activeKey(side, slot);
  const m = monByKey(key);
  el.classList.toggle("empty", !m);
  if (!m) { el.dataset.key = ""; return; }
  const name = nameOf(m);
  if (el.dataset.key !== key || el.dataset.species !== m.speciesId || el.dataset.lang !== getLang()) {
    el.dataset.key = key; el.dataset.species = m.speciesId; el.dataset.lang = getLang();
    el.classList.remove("leave");
    el.querySelector(".em").innerHTML = emblemFor(m);
    el.querySelector(".token").setAttribute("aria-label", name);
    el.querySelector(".plate-name").textContent = name;
  }
  el.classList.toggle("fainted", !!m.fainted);
  el.classList.toggle("mega", !!m.megaEvolved);
  const st = el.querySelector(".status-tag");
  st.className = `status-tag ${m.status || ""} ${m.status && !m.fainted ? "" : "hidden"}`;
  st.textContent = m.status ? t(`st_${m.status}`) : "";
  const boosts = Object.entries(m.boosts || {}).filter(([, v]) => v);
  el.querySelector(".plate-boosts").innerHTML = boosts.map(([k, v]) => `<span class="boost ${v < 0 ? "neg" : ""}">${esc(t(`stat_${k}`))} ${v > 0 ? "+" : ""}${v}</span>`).join("");
  const hp = hpOf(m);
  const bar = el.querySelector(".hp i");
  bar.className = hpClass(hp.pct);
  bar.style.width = `${hp.pct}%`;
  tweenHp(el.querySelector(".plate-hp"), m, hp.text, animate);
}
function tweenHp(node, m, text, animate) {
  const target = m.fainted ? 0 : m.hp;
  const from = Number(node.dataset.hp);
  node.dataset.hp = String(target);
  if (!animate || !Number.isFinite(from) || from === target || window.matchMedia("(prefers-reduced-motion: reduce)").matches) { node.textContent = text; return; }
  const t0 = performance.now(), dur = 520;
  const fmt = (v) => (m.hpIsPercent ? `${Math.round(v)}%` : `${Math.round(v)}/${m.maxHp}`);
  const tick = (now) => {
    const p = Math.min(1, (now - t0) / dur);
    node.textContent = p >= 1 ? text : fmt(from + (target - from) * p);
    if (p < 1 && node.isConnected) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* ================= effects ================= */
function anim(el, cls, ms = 700) {
  if (!el) return;
  el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls);
  later(() => el.classList.remove(cls), ms);
}
function runFx(fx) {
  const el = fx.key ? battlerEl(fx.key) : fx.side ? R.el.querySelector(`#bt-${SIDE_NAME[fx.side]}-${fx.slot}`) : null;
  switch (fx.kind) {
    case "lunge": return anim(el, "lunge", 500);
    case "hit": return anim(el, "hit", 550);
    case "shield": return anim(el, "shield", 950);
    case "enter": return anim(el, "enter", 600);
    case "leave": return anim(el, "leave", 2000);
    case "megaburst": return anim(el, "megaburst", 950);
    case "statup": return anim(el, "statup", 1000);
    case "statdown": return anim(el, "statdown", 1000);
    case "faint": return null; // the fainted class (set by the stage sync) animates it
    case "callout": {
      if (!el) return null;
      const c = document.createElement("div");
      c.className = `callout ${fx.cls || ""}`;
      c.textContent = fx.text;
      el.querySelector(".token").appendChild(c);
      return later(() => c.remove(), 1200);
    }
    case "banner": {
      if (!fx.key) return null;
      const b = document.createElement("div");
      b.className = `ability-banner ${SIDE_NAME[fx.key.split(":")[0]]}`;
      b.textContent = `${nameOf(monByKey(fx.key))} · ${fx.text}`;
      R.$("stage").appendChild(b);
      return later(() => b.remove(), 1500);
    }
    case "streak": return drawStreaks(fx);
    default: return null;
  }
}
function drawStreaks(fx) {
  const stage = R.$("stage").getBoundingClientRect();
  const center = (key) => {
    const el = battlerEl(key);
    if (!el) return null;
    const r = el.querySelector(".token").getBoundingClientRect();
    return [((r.left + r.width / 2 - stage.left) / stage.width) * 100, ((r.top + r.height / 2 - stage.top) / stage.height) * 100];
  };
  const a = center(fx.from);
  if (!a) return;
  const svg = R.$("streaks");
  const paths = (fx.to || []).map(center).filter(Boolean).map(([x, y]) => {
    const mx = (a[0] + x) / 2, my = Math.min(a[1], y) - 12;
    return `<path d="M${a[0].toFixed(1)} ${a[1].toFixed(1)} Q${mx.toFixed(1)} ${my.toFixed(1)} ${x.toFixed(1)} ${y.toFixed(1)}" pathLength="100" vector-effect="non-scaling-stroke" stroke="${fx.color}" style="color:${fx.color}"/>`;
  });
  svg.innerHTML = paths.join("");
  later(() => { svg.innerHTML = ""; }, 700);
}

/* ================= after playback: next request or result ================= */
function afterPlayback() {
  if (!R) return;
  clearTimers();
  const s = R.server;
  if (s.status !== "active") {
    R.mode = "over";
    renderAll();
    renderSide();
    showResult();
    R.ctx.clearSession();
    R.ctx.refreshScoreboard().then(() => R && updateResultRecord());
    return;
  }
  const ui = s.ui || {};
  if (ui.requires_action && ["move", "pivot", "replacement"].includes(ui.phase)) {
    R.comp = createComposer(ui);
    R.lastSide = (ui.active_request && ui.active_request.side && ui.active_request.side.pokemon) || R.lastSide;
    R.comp.autoFill();
    R.armed = false;
    R.pending = null;
    const open = openSlots();
    R.step = open.length ? open[0] : 0;
    R.mode = open.length ? phaseMode() : "confirm";
    R.$("text").innerHTML = idleText();
    renderAll();
    renderSide();
    startIdleTimer();
  } else {
    R.mode = "idle";
    renderAll();
    renderSide();
  }
}
function openSlots() {
  return [0, 1].filter((i) => !R.comp.selection[i] && !R.comp.options(i).onlyPass);
}
function idleText() {
  if (!R || !R.comp || !INPUT_MODES.has(R.mode)) return R ? R.$("text").innerHTML : "";
  const turn = Math.max(1, R.view.turn || 1);
  if (phaseMode() === "switch") {
    const mon = nameOf(monByKey(activeKey(MY, R.step)));
    return esc(t(R.server.ui.phase === "replacement" ? "forcedSwitch" : "chooseSwitch", { mon }));
  }
  return esc(t(openSlots().length + countSelectedNonPass() > 1 ? "turnIdle" : "turnIdleSingle", { turn }));
}
function countSelectedNonPass() {
  return [0, 1].filter((i) => R.comp.selection[i] && !R.comp.options(i).onlyPass).length;
}
function startIdleTimer() {
  later(() => {
    if (!R || !INPUT_MODES.has(R.mode)) return;
    R.$("text").textContent = t("idleWarn");
    toast(t("idleWarn"), 6000);
  }, 240000);
}

/* ================= command deck ================= */
const CAT_ICON = {
  Physical: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 1l1.6 4.4L14 4l-2.3 4L14 12l-4.4-1.4L8 15l-1.6-4.4L2 12l2.3-4L2 4l4.4 1.4z"/></svg>',
  Special: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="1.8"/><circle cx="8" cy="8" r="2.4" fill="currentColor"/></svg>',
  Status: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 2a6 6 0 1 0 0 12z"/><circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>',
};
const TARGET_LABEL = { allAdjacentFoes: "t_bothFoes", allAdjacent: "t_allOthers", self: "t_self", allySide: "t_allySide", allyTeam: "t_allySide", foeSide: "t_foeSide", all: "t_field", randomNormal: "t_random", adjacentAlly: "t_ally" };

function actionText(code, slot) {
  if (code == null) return "";
  const a = R.comp.action(code, slot);
  if (!a) return "";
  if (a.kind === "pass") return "—";
  if (a.kind === "switch") {
    const e = (R.server.human_team || []).find((x) => x.roster_id === a.roster_id);
    return `${t("switchBtn")} → ${e ? gameName("species", e.species_id, e.species) : a.roster_id}`;
  }
  const mv = gameName("moves", a.move_id, a.move_id);
  const tgt = targetMon(a.target);
  const label = tgt ? ` → ${nameOf(tgt)}` : (() => { const info = moveInfo(a.move_id); const k = info && TARGET_LABEL[info.target]; return k ? ` (${t(k)})` : ""; })();
  return `${a.mechanic && a.mechanic !== "none" ? "✦ " : ""}${mv}${label}`;
}
function targetMon(target) {
  if (!target) return null;
  return target > 0 ? monByKey(activeKey(FOE, target - 1)) : monByKey(activeKey(MY, -target - 1));
}
function stepsHtml(clickable) {
  const pills = [0, 1].map((i) => {
    const m = monByKey(activeKey(MY, i));
    if (!m || R.comp.options(i).onlyPass) return "";
    const code = R.comp.selection[i];
    const cls = R.mode === "confirm" ? "done" : i === R.step ? "current" : code != null ? "done" : "";
    const inner = `<span class="em">${emblemFor(m)}</span><span>${esc(nameOf(m))}</span>${code != null ? `<span class="step-act">· ${esc(actionText(code, i))}</span>` : ""}`;
    return clickable ? `<button type="button" class="step ${cls}" data-act="edit" data-slot="${i}">${inner}</button>` : `<span class="step ${cls}">${inner}</span>`;
  });
  pills.push(`<span class="step confirm-step ${R.mode === "confirm" ? "current" : ""}">${esc(t("stepConfirm"))}</span>`);
  return `<div class="deck-steps">${pills.join("")}</div>`;
}
function summaryHtml(locked) {
  const rows = [0, 1].map((i) => {
    const m = monByKey(activeKey(MY, i));
    const code = (locked || R.comp.selection)[i];
    if (!m || code == null || R.comp.action(code, i).kind === "pass") return "";
    return `<div class="summary-row"><span class="em">${emblemFor(m)}</span><div><b>${esc(nameOf(m))}</b><div>${esc(actionText(code, i))}</div></div>
      ${locked ? "" : `<button class="btn ghost sm" type="button" data-act="edit" data-slot="${i}">${esc(t("change"))}</button>`}</div>`;
  }).join("");
  return `<div class="summary-list ${locked ? "locked" : ""}">${rows}</div>`;
}
function renderDeck() {
  if (!R) return;
  const deck = R.$("deck");
  deck.classList.toggle("hidden", R.mode === "over");
  if (R.mode === "over") { deck.innerHTML = ""; return; }
  if (R.mode === "waiting" || R.mode === "playing" || R.mode === "idle") {
    const locked = R.locked && R.comp ? summaryHtml(R.locked) : "";
    const waitText = R.mode === "waiting" ? (R.waitText || t("waiting")) : "";
    deck.innerHTML = `${locked}${waitText ? `<div class="waiting"><div class="dots"><i></i><i></i><i></i></div><div>${esc(waitText)}</div></div>` : ""}
      ${R.mode === "idle" ? `<div class="waiting"><button class="btn" type="button" data-act="sync">${esc(t("retry"))}</button></div>` : ""}`;
    return;
  }
  const i = R.step;
  const mon = monByKey(activeKey(MY, i));
  if (R.mode === "confirm") {
    deck.innerHTML = `${stepsHtml(true)}<div class="deck-prompt"><h3>${esc(t("confirmTitle"))}</h3></div>${summaryHtml(null)}
      <div class="confirm-row"><button class="btn primary lg" type="button" data-act="confirm" data-r="confirm">${esc(t("confirm"))} <kbd>⏎</kbd></button></div>`;
    R.$("confirm").focus({ preventScroll: true });
    return;
  }
  const opts = R.comp.options(i);
  const passNotes = [0, 1].filter((k) => R.comp.options(k).onlyPass && monByKey(activeKey(MY, k)) && !monByKey(activeKey(MY, k)).fainted)
    .map((k) => `<p class="deck-note">${esc(t("passNote", { mon: nameOf(monByKey(activeKey(MY, k))) }))}</p>`).join("");
  if (R.mode === "target") {
    const mv = R.pending;
    deck.innerHTML = `${stepsHtml(true)}<div class="deck-prompt"><h3>${esc(t("chooseTarget", { move: gameName("moves", mv.moveId, mv.moveId) }))}</h3><span class="hint-note">${esc(t("hintNote"))}</span></div>
      <div class="target-grid">${mv.targets.map((tg, n) => {
        const m = targetMon(tg.target);
        if (!m) return "";
        const foe = tg.target > 0;
        const mult = foe ? hintFor(mv.moveId, m) : null;
        return `<button class="target-btn" type="button" data-act="target" data-code="${tg.code}"><span class="em">${emblemFor(m)}</span>
          <span><b>${esc(nameOf(m))}</b><small>${esc(t(foe ? "foe" : "ally"))} ${mult != null ? `· ${effBadge(mult)} ${esc(effWord(mult))}` : ""} <kbd>${n + 1}</kbd></small></span></button>`;
      }).join("")}</div>
      <div style="margin-top:10px"><button class="btn ghost sm" type="button" data-act="back">← ${esc(t("back"))} <kbd>Esc</kbd></button></div>`;
    applyTargetMarks();
    return;
  }
  if (R.mode === "switch") {
    const forced = phaseMode() === "switch";
    const heading = forced && R.server.ui.phase === "replacement" ? t("forcedSwitch", { mon: nameOf(mon) }) : t("chooseSwitch", { mon: nameOf(mon) });
    deck.innerHTML = `${stepsHtml(true)}<div class="deck-prompt"><h3>${esc(heading)}</h3></div>${passNotes}
      <div class="switch-strip">${opts.switches.map((sw, n) => {
        const e = (R.server.human_team || []).find((x) => x.roster_id === sw.rosterId);
        const rp = reqPokemon(sw.rosterId);
        const c = parseCond(rp && rp.condition);
        const pct = c.max ? (100 * c.hp) / c.max : 100;
        const fake = e ? { speciesId: e.species_id, species: e.species, types: e.types } : null;
        return `<button class="switch-card" type="button" data-act="choose" data-code="${sw.code}"><span class="em">${fake ? emblemFor(fake) : ""}</span>
          <span><b>${esc(e ? gameName("species", e.species_id, e.species) : sw.rosterId)}</b><div class="hp"><i class="${hpClass(pct)}" style="width:${pct}%"></i></div>
          <small class="tnum">${c.max ? `${c.hp}/${c.max}` : ""} ${c.status ? esc(t(`st_${c.status}`)) : ""} <kbd>${n + 1}</kbd></small></span></button>`;
      }).join("")}</div>
      ${forced ? "" : `<div style="margin-top:10px"><button class="btn ghost sm" type="button" data-act="back">← ${esc(t("back"))} <kbd>Esc</kbd></button></div>`}`;
    return;
  }
  // move mode
  const ra = reqActive(i);
  const reqMoves = (ra && ra.moves) || [];
  const mechs = [...new Set(opts.moves.flatMap((m) => Object.keys(m.mechanics).filter((k) => k !== "none")))];
  const mega = mechs[0];
  const entry = teamEntry(mon);
  deck.innerHTML = `${stepsHtml(true)}<div class="deck-prompt"><h3>${esc(t("whatWill", { mon: nameOf(mon) }))}</h3></div>${passNotes}
    <div class="deck-body">
      <div class="move-grid">${reqMoves.map((rm, j) => {
        const legal = opts.moves.find((m) => m.moveSlot === j + 1);
        const info = moveInfo(rm.id) || {};
        const type = info.type || "Normal";
        const tl = TARGET_LABEL[info.target || rm.target];
        const power = info.category && info.category !== "Status" ? (info.base_power ? t("power", { n: info.base_power }) : t("powerVaries")) : "";
        const acc = info.accuracy === true ? t("accAlways") : info.accuracy ? t("acc", { n: info.accuracy }) : "";
        const why = !legal ? (rm.pp === 0 ? t("disabledNoPP") : t("disabledGeneric")) : "";
        return `<button class="move-btn" type="button" data-act="move" data-slot="${j}" style="--c:${typeColor(type)}" ${legal ? "" : "disabled"}>
          <div class="mv-top"><span class="mv-name">${esc(gameName("moves", rm.id, rm.move))}</span><span class="mv-pp">${rm.pp}/${rm.maxpp}</span></div>
          <div class="mv-meta">${typePill(type, typeName(type))}${info.category ? `<span class="cat">${CAT_ICON[info.category] || ""}<span class="cat-txt">${esc(t(info.category.toLowerCase()))}</span></span>` : ""}
            ${power ? `<span>${esc(power)}</span>` : ""}${acc ? `<span class="acc">${esc(acc)}</span>` : ""}
            ${info.priority ? `<span class="mv-tag">${esc(t("priority", { n: (info.priority > 0 ? "+" : "") + info.priority }))}</span>` : ""}${tl ? `<span class="mv-tag">${esc(t(tl))}</span>` : ""}
            ${why ? `<span class="mv-why">${esc(why)}</span>` : ""}</div>
          <span class="mv-kbd">${j + 1}</span></button>`;
      }).join("")}</div>
      <div class="deck-side">
        ${mega ? `<button class="side-action" type="button" data-act="mega" aria-pressed="${R.armed}"><span class="gem"></span><span>${esc(t("megaEvolve"))}<small>${esc(entry ? gameName("items", entry.item_id, entry.item) : "")}</small></span></button>` : ""}
        <button class="side-action" type="button" data-act="switch" ${opts.switches.length ? "" : "disabled"}><span class="ico">⇄</span><span>${esc(t("switchBtn"))} <kbd>S</kbd><small>${esc(t("benchCount", { n: opts.switches.length }))}</small></span></button>
        ${openSlots().indexOf(i) > 0 || (i === 1 && R.comp.selection[0] != null && !R.comp.options(0).onlyPass) ? `<button class="btn ghost" type="button" data-act="back">← ${esc(t("back"))}</button>` : ""}
      </div>
    </div>`;
  applyTargetMarks();
}
function hintFor(moveId, m) {
  const info = moveInfo(moveId);
  if (!info || info.category === "Status") return null;
  const entry = teamEntry(m);
  const revealed = m.revealed && m.revealed.abilityId;
  const known = !!revealed || (R.server.sheet_mode === "ots" && !!entry && !m.megaEvolved);
  return effectiveness(info.type, infoFor(m).types, getDex(), { abilityId: revealed || (entry && entry.ability_id) || null, abilityKnown: known });
}
function effBadge(mult) {
  const cls = mult === 0 ? "x0" : mult >= 4 ? "x4" : mult >= 2 ? "x2" : mult <= 0.25 ? "x025" : mult < 1 ? "x05" : "x1";
  const txt = mult === 0 ? "×0" : mult === 0.5 ? "×½" : mult === 0.25 ? "×¼" : `×${mult}`;
  return `<span class="eff ${cls}">${txt}</span>`;
}
const effWord = (m) => (m === 0 ? t("effNone") : m > 1 ? t("effSuper") : m < 1 ? t("effNot") : t("effNeutral"));
function applyTargetMarks() {
  if (!R) return;
  $$(".battler", R.el).forEach((b) => { b.classList.remove("targetable", "commanding"); const h = b.querySelector(".target-hint"); if (h) h.remove(); });
  if (R.mode === "target" && R.pending) {
    for (const tg of R.pending.targets) {
      const side = tg.target > 0 ? FOE : MY;
      const slot = tg.target > 0 ? tg.target - 1 : -tg.target - 1;
      const el = R.el.querySelector(`#bt-${SIDE_NAME[side]}-${slot}`);
      if (!el) continue;
      el.classList.add("targetable");
      el.dataset.code = String(tg.code);
      const m = monByKey(activeKey(side, slot));
      const mult = side === FOE && m ? hintFor(R.pending.moveId, m) : null;
      if (mult != null) {
        const h = document.createElement("span");
        h.className = "target-hint";
        h.textContent = mult === 0 ? "×0" : mult === 0.5 ? "×½" : mult === 0.25 ? "×¼" : `×${mult}`;
        el.querySelector(".token").appendChild(h);
      }
    }
  } else if (INPUT_MODES.has(R.mode) && R.mode !== "confirm") {
    const el = R.el.querySelector(`#bt-you-${R.step}`);
    if (el) el.classList.add("commanding");
  }
}

/* ================= choosing ================= */
function chooseMove(j) {
  const i = R.step;
  const opts = R.comp.options(i);
  const legal = opts.moves.find((m) => m.moveSlot === j + 1);
  if (!legal) return;
  const mechs = Object.keys(legal.mechanics).filter((k) => k !== "none");
  const mech = R.armed && mechs.length ? mechs[0] : "none";
  const targets = legal.mechanics[mech] || legal.mechanics.none || Object.values(legal.mechanics)[0] || [];
  if (targets.length === 1) return choose(targets[0].code);
  if (!targets.length) return;
  R.pending = { slot: i, moveSlot: j + 1, moveId: legal.moveId, targets };
  R.mode = "target";
  renderDeck();
}
function choose(code) {
  const i = R.step;
  try {
    R.comp.select(i, code);
  } catch {
    R.comp.clear(1 - i);
    R.comp.select(i, code);
  }
  R.pending = null;
  R.armed = false;
  // A choice can leave the partner with only "pass" (e.g. both must switch, one bench Pokémon left).
  R.comp.autoFill();
  sfx("tick", R.ctx.soundOn());
  const open = openSlots();
  if (open.length) { R.step = open[0]; R.mode = phaseMode(); } else { R.mode = "confirm"; }
  renderDeck();
  renderStage(false);
}
function edit(i) {
  if (R.comp.options(i).onlyPass) return;
  R.comp.clear(i);
  // If the partner was auto-filled with "pass" only because of this slot's choice, reopen it.
  const o = 1 - i;
  const sel = R.comp.selection[o];
  if (sel != null && R.comp.action(sel, o).kind === "pass" && !R.comp.options(o).onlyPass) R.comp.clear(o);
  R.step = i;
  R.pending = null;
  R.armed = false;
  R.mode = phaseMode();
  renderDeck();
  renderStage(false);
}
function back() {
  if (R.mode === "target" || (R.mode === "switch" && phaseMode() === "move")) { R.mode = "move"; R.pending = null; renderDeck(); renderStage(false); return; }
  if (R.mode === "move" && R.step === 1 && R.comp.selection[0] != null && !R.comp.options(0).onlyPass) edit(0);
}

/* ================= server round trips ================= */
async function submit() {
  if (!R || R.busy || R.mode !== "confirm") return;
  const idx = R.comp.commandIndex();
  if (idx == null) return;
  R.busy = true;
  clearTimers();
  R.locked = R.comp.selection.slice();
  R.mode = "waiting";
  R.waitText = t("waiting");
  renderDeck();
  renderBar();
  renderStage(false);
  if (R.server.model_kind === "expert") later(() => { if (R && R.mode === "waiting") { R.waitText = t("waitingExpert"); renderDeck(); } }, 2000);
  later(() => { if (R && R.mode === "waiting") { R.waitText = t("waitingSlow"); renderDeck(); } }, 6000);
  const battleId = R.server.battle_id;
  try {
    const next = await api(`/api/battles/${encodeURIComponent(battleId)}/action`, {
      method: "POST",
      body: { decision_id: R.server.ui.decision_id, command_index: idx, log_since: R.logCount },
      onBusy: () => { if (R) { R.waitText = t("waitingSlow"); renderDeck(); } },
    });
    if (!R || R.server.battle_id !== battleId) return;
    await handleState(next);
  } catch (err) {
    if (!R) return;
    await recover(err, submit);
  } finally {
    if (R) { R.busy = false; renderBar(); } // the bar hid Forfeit while busy
  }
}
async function handleState(next) {
  R.ctx.hideError();
  R.server = next;
  R.ctx.setBattle(next);
  if (next.rejection_notice) toast(t("err_illegal_action"));
  const offset = next.log_offset || 0;
  if (offset > R.logCount) { await resync(); return; } // gap in the log: fetch from our cursor instead
  const lines = (next.public_log || []).slice(Math.max(0, R.logCount - offset));
  clearTimers();
  R.mode = "playing";
  renderDeck();
  renderBar();
  await R.director.play(beatStream(lines, false));
  if (!R) return;
  R.locked = null;
  afterPlayback();
}
async function resync() {
  const next = await api(`/api/battles/${encodeURIComponent(R.server.battle_id)}?since=${R.logCount}`);
  next.log_offset = Math.min(next.log_offset || 0, R.logCount); // never loops back through the gap check
  await handleState(next);
}
/** Resync with a retry that keeps working until the server answers. */
function resyncWithRetry() {
  return resync().catch((err) => {
    if (!R) return;
    R.mode = "idle";
    renderAll();
    R.ctx.showError(err, () => resyncWithRetry());
  });
}
async function recover(err, retry) {
  if (["stale_decision", "illegal_action"].includes(err.code)) {
    toast(R.ctx.errorText(err));
    await resyncWithRetry();
    return;
  }
  if (["battle_not_found", "invalid_token"].includes(err.code)) {
    R.ctx.showError(err);
    R.ctx.clearSession();
    return;
  }
  // Network or server trouble: keep the orders, offer a retry (the decision id makes it idempotent).
  R.mode = "confirm";
  renderDeck();
  R.ctx.showError(err, () => retry());
}
async function forfeit() {
  if (!R || R.server.status !== "active" || R.busy || R.director.playing || R.mode === "waiting") return;
  if (!(await confirmDialog(t("forfeitConfirm")))) return;
  if (!R || R.busy || R.director.playing) return;
  R.busy = true;
  renderBar();
  try {
    const next = await api(`/api/battles/${encodeURIComponent(R.server.battle_id)}/forfeit`, { method: "POST", body: { log_since: R.logCount } });
    await handleState(next);
  } catch (err) {
    R.ctx.showError(err);
  } finally {
    if (R) { R.busy = false; renderBar(); }
  }
}

/* ================= result ================= */
function showResult() {
  const s = R.server;
  const ov = R.$("result");
  let title, cls, line;
  if (s.winner === "human") { title = t("victory"); cls = "win"; line = t("resultWin", { n: s.turn || R.view.turn }); }
  else if (s.winner === "bot") { title = t("defeat"); cls = "loss"; line = s.terminal_reason === "human_forfeit" ? t("resultForfeit") : t("resultLoss", { n: s.turn || R.view.turn }); }
  else if (s.winner === "draw") { title = t("draw"); cls = "neutral"; line = t("resultDraw", { n: s.turn || R.view.turn }); }
  else { title = t("closedTitle"); cls = "neutral"; line = t("resultAbandoned"); }
  const seen = Object.values(monsOf(MY)).filter((m) => m.hp !== null);
  const mine = (R.lastSide || []).map((p) => {
    const rid = String(p.ident || "").split(": ")[1];
    const live = seen.find((m) => m.rosterId === rid);
    if (live) return live;
    const e = (R.server.human_team || []).find((x) => x.roster_id === rid);
    return e ? { speciesId: e.species_id, species: e.species, fainted: /fnt/.test(p.condition || "") } : null;
  }).filter(Boolean);
  if (!mine.length) mine.push(...seen);
  const confetti = cls === "win" && !window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ? `<div class="confetti">${Array.from({ length: 60 }, (_, k) => `<i style="left:${Math.random() * 100}%;background:${["#ffc940", "#3aa8ff", "#ff6262", "#35d07f", "#c084fc"][k % 5]};animation-delay:${(Math.random() * 0.8).toFixed(2)}s"></i>`).join("")}</div>` : "";
  ov.innerHTML = `${confetti}<div class="result-card ${cls}" role="dialog" aria-labelledby="result-title"><h2 id="result-title">${esc(title)}</h2>
    <p>${esc(line)}<br><span data-r="record-line"></span></p>
    <div class="result-mons">${mine.map((m) => `<span class="em ${m.fainted ? "down" : ""}">${emblemFor(m, { mega: m.megaEvolved })}</span>`).join("")}</div>
    <div class="result-actions">
      <button class="btn primary" type="button" data-act="rematch">${esc(t("rematch"))}</button>
      <button class="btn" type="button" data-act="another">${esc(t("another"))}</button>
      ${s.winner && s.winner !== "none" ? `<a class="btn ghost" href="${esc(replayUrl(s.battle_id))}" target="_blank" rel="noopener">${esc(t("replay"))} ↗</a>` : ""}
    </div></div>`;
  ov.classList.remove("hidden");
  updateResultRecord();
  const first = ov.querySelector("[data-act='rematch']");
  if (first) first.focus({ preventScroll: true });
}
function updateResultRecord() {
  const rec = R.ctx.record();
  const el = R.$("result") && R.$("result").querySelector("[data-r='record-line']");
  if (el && rec) el.textContent = t("resultRecord", { b: rec.bot_wins, p: rec.bot_losses });
}

/* ================= side panel ================= */
function logHtml(entry) {
  return entry.turn ? `<div class="log-turn">${esc(t("turn", { n: entry.turn }))}</div>` : `<div class="log-line ${entry.strong ? "strong" : ""}">${entry.html}</div>`;
}
function appendLog(entry) {
  if (!R) return;
  const panel = R.$("panel-log");
  panel.insertAdjacentHTML("beforeend", logHtml(entry));
  panel.scrollTop = panel.scrollHeight;
}
function renderSide() {
  if (!R) return;
  const panel = R.$("panel-log");
  panel.innerHTML = R.log.map(logHtml).join("");
  panel.scrollTop = panel.scrollHeight;
  R.$("panel-log").classList.toggle("hidden", R.tab !== "log");
  R.$("panel-teams").classList.toggle("hidden", R.tab !== "teams");
  if (R.tab === "teams") renderTeams();
}
function setLine(e, revealed) {
  const parts = [];
  const item = (revealed && revealed.itemId) || (e && e.item_id);
  const ability = (revealed && revealed.abilityId) || (e && e.ability_id);
  if (item) parts.push(esc(gameName("items", item)));
  if (ability) parts.push(esc(gameName("abilities", ability)));
  const moves = (e && e.move_ids) || (revealed && revealed.moveIds) || [];
  return `${parts.length ? `<small>${parts.join(" · ")}</small>` : ""}${moves.length ? `<div class="pc-moves">${moves.map((id) => { const info = moveInfo(id); return `<span style="--c:${info ? typeColor(info.type) : "var(--line)"}">${esc(gameName("moves", id))}</span>`; }).join("")}</div>` : ""}`;
}
function renderTeams() {
  const mine = (R.lastSide || []).map((p) => {
    const rid = String(p.ident || "").split(": ")[1];
    const e = (R.server.human_team || []).find((x) => x.roster_id === rid);
    const live = Object.values(monsOf(MY)).find((m) => m.rosterId === rid && m.hp !== null);
    const c = parseCond(p.condition);
    const hp = live ? hpOf(live) : { pct: c.max ? (100 * c.hp) / c.max : 100, text: c.max ? `${c.hp}/${c.max}` : "" };
    const fainted = live ? live.fainted : c.fainted;
    const onField = live && R.view.sides[MY].active.includes(live.key) && !live.fainted;
    const fake = live || (e ? { speciesId: e.species_id, species: e.species } : null);
    return `<div class="mini-mon">${fake ? `<span class="em">${emblemFor(fake)}</span>` : "<span></span>"}<div><b>${esc(fake ? nameOf(fake) : rid)}</b>
      <div class="hp"><i class="${hpClass(hp.pct)}" style="width:${fainted ? 0 : hp.pct}%"></i></div>
      <small>${esc(fainted ? t("faintedTag") : onField ? t("onField") : t("bench"))} · ${esc(hp.text)}</small>${setLine(e, null)}</div></div>`;
  }).join("");
  const open = R.server.sheet_mode === "ots";
  const foes = (R.server.opponent_sheet || []).map((e) => {
    const live = Object.values(monsOf(FOE)).filter((m) => m.hp !== null).find((m) => m.speciesId === e.species_id || (e.mega && m.speciesId === e.mega.species_id) || toId(String(m.species).split("-Mega")[0]) === e.species_id);
    const shown = live || { speciesId: e.species_id, species: e.species };
    const hp = live ? hpOf(live) : null;
    const state = live ? (live.fainted ? t("faintedTag") : R.view.sides[FOE].active.includes(live.key) ? t("onField") : t("bench")) : t("notSeen");
    return `<div class="mini-mon" style="${live ? "" : "opacity:.65"}"><span class="em">${emblemFor(shown)}</span><div><b>${esc(nameOf(shown))}</b>
      ${hp ? `<div class="hp"><i class="${hpClass(hp.pct)}" style="width:${live.fainted ? 0 : hp.pct}%"></i></div>` : ""}
      <small>${esc(state)}${hp ? ` · ${esc(hp.text)}` : ""}</small>${open ? setLine(e, null) : setLine(null, live && live.revealed)}</div></div>`;
  }).join("");
  R.$("panel-teams").innerHTML = `<div class="side-heading">${esc(t("yourTeam"))}</div>${mine}<div class="side-heading">${esc(t("botTeam"))}</div>${foes}`;
}

/* ================= inspect popover ================= */
function inspect(sideName, slot) {
  const side = sideName === "you" ? MY : FOE;
  const m = monByKey(activeKey(side, slot));
  const box = R.$("inspect");
  if (!m) return;
  const e = teamEntry(m);
  const open = side === MY || R.server.sheet_mode === "ots";
  const hp = hpOf(m);
  const boosts = Object.entries(m.boosts || {}).filter(([, v]) => v).map(([k, v]) => `${t(`stat_${k}`)} ${v > 0 ? "+" : ""}${v}`).join(" · ");
  box.innerHTML = `<button class="x" type="button" data-act="close-inspect" aria-label="${esc(t("close"))}">✕</button>
    <h4>${esc(nameOf(m))} ${infoFor(m).types.map((ty) => typePill(ty, typeName(ty))).join("")}</h4>
    <div class="row"><b>HP</b> ${esc(hp.text)}${m.status ? ` · ${esc(t(`st_${m.status}`))}` : ""}${boosts ? ` · ${esc(boosts)}` : ""}</div>
    ${open && e ? `<div class="row">${setLine(e, null)}</div>` : m.revealed && (m.revealed.itemId || m.revealed.abilityId || (m.revealed.moveIds || []).length) ? `<div class="row">${setLine(null, m.revealed)}</div>` : `<div class="row">${esc(t("inspectUnknown"))}</div>`}`;
  const token = R.el.querySelector(`#bt-${sideName}-${slot} .token`).getBoundingClientRect();
  const stage = R.$("stage").getBoundingClientRect();
  box.classList.remove("hidden");
  const w = box.offsetWidth, h = box.offsetHeight;
  let x = token.left - stage.left + token.width / 2 - w / 2;
  let y = sideName === "foe" ? token.bottom - stage.top + 8 : token.top - stage.top - h - 8;
  x = Math.max(8, Math.min(stage.width - w - 8, x));
  y = Math.max(8, Math.min(stage.height - h - 8, y));
  box.style.left = `${x}px`;
  box.style.top = `${y}px`;
  box.querySelector("[data-act='close-inspect']").focus({ preventScroll: true });
}

/* ================= events ================= */
function onClick(e) {
  if (!R) return;
  const el = e.target.closest("[data-act], [data-speed], [data-tab]");
  if (!el) { R.$("inspect").classList.add("hidden"); return; }
  if (el.dataset.speed != null) {
    R.speed = Number(el.dataset.speed);
    saveSpeed(R.speed);
    $$("[data-speed]", R.el).forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.speed) === R.speed)));
    return;
  }
  if (el.dataset.tab) { R.tab = el.dataset.tab; renderBar(); renderSide(); return; }
  const act = el.dataset.act;
  if (act !== "close-inspect" && act !== "token") R.$("inspect").classList.add("hidden");
  switch (act) {
    case "token": {
      const battler = el.closest(".battler");
      if (R.mode === "target" && battler.classList.contains("targetable")) { choose(Number(battler.dataset.code)); return; }
      inspect(el.dataset.side, Number(el.dataset.slot));
      return;
    }
    case "close-inspect": R.$("inspect").classList.add("hidden"); return;
    case "advance": if (!e.target.closest("button")) R.director.advance(); return;
    case "skip": R.director.skip(); return;
    case "move": chooseMove(Number(el.dataset.slot)); return;
    case "target": case "choose": choose(Number(el.dataset.code)); return;
    case "mega": R.armed = !R.armed; el.setAttribute("aria-pressed", String(R.armed)); sfx("tick", R.ctx.soundOn()); return;
    case "switch": R.mode = "switch"; renderDeck(); renderStage(false); return;
    case "back": back(); return;
    case "edit": edit(Number(el.dataset.slot)); return;
    case "confirm": submit(); return;
    case "sync": resyncWithRetry(); return;
    case "forfeit": forfeit(); return;
    case "open-side": R.$("side").classList.add("open"); renderSide(); return;
    case "close-side": R.$("side").classList.remove("open"); return;
    case "rematch": R.ctx.rematch(); return;
    case "another": R.ctx.anotherTeam(); return;
    default: return;
  }
}
function onKey(e) {
  if (!R || e.defaultPrevented || shortcutsBlocked(e)) return;
  if (e.key === "Escape") {
    if (!R.$("inspect").classList.contains("hidden")) { R.$("inspect").classList.add("hidden"); return; }
    if (R.$("side").classList.contains("open")) { R.$("side").classList.remove("open"); return; }
    if (INPUT_MODES.has(R.mode)) back();
    return;
  }
  if (R.director.playing) {
    if (e.key === " " || e.key === "Enter") { e.preventDefault(); R.director.advance(); }
    return;
  }
  const n = Number(e.key);
  if (R.mode === "move") {
    if (n >= 1 && n <= 4) { e.preventDefault(); chooseMove(n - 1); }
    else if (e.key.toLowerCase() === "m") { const b = R.el.querySelector("[data-act='mega']"); if (b) b.click(); }
    else if (e.key.toLowerCase() === "s") { const b = R.el.querySelector("[data-act='switch']"); if (b && !b.disabled) b.click(); }
  } else if (R.mode === "target" || R.mode === "switch") {
    const items = $$(R.mode === "target" ? ".target-btn" : ".switch-card", R.el);
    if (n >= 1 && n <= items.length) { e.preventDefault(); items[n - 1].click(); }
  } else if (R.mode === "confirm" && e.key === "Enter" && e.target === document.body) {
    e.preventDefault(); submit();
  }
}
