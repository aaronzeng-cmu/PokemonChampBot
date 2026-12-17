// Exhibition app shell: header, team select, waiting line, resume, team preview, modals.
// The battle screen itself lives in battle.js.
import { api, request, ApiError, setPlayerToken, API_BASE } from "./api.js";
import { t, setLang, detectLang, getLang, LANGS, setDex, gameName, typeName } from "./i18n.js";
import { emblemSvg, typePill, monogram, typeColor } from "./emblem.js";
import { esc, $, $q, $$, toast, showModal, hideModal, confirmDialog } from "./ui.js";
import { mountBattle, unmountBattle, rerenderBattle } from "./battle.js";

const SESSION_KEY = "vgc_exhibition_active_battle_v2";
const PREFS_KEY = "vgc_exhibition_prefs_v1";

const S = {
  config: null,
  scoreboard: null,
  dexCache: {},
  screen: "select",
  teamId: null,
  opp: "standard",
  sheet: "ots",
  sound: false,
  queue: null,       // { ticket, kind, position, eta, body, timer }
  battle: null,      // last battle state from the server
  order: [],         // preview picks (indices into human_team)
  previewTab: "you",
  busy: false,
};

/* ---------------- helpers ---------------- */
const code = () => (S.config && (S.config.regulation_display || S.config.regulation)) || "";
const lang = () => getLang();
export function monName(m) {
  // m: a team/sheet mon (species_id + English species) or a species id string
  if (!m) return "";
  if (typeof m === "string") return gameName("species", m, m);
  return gameName("species", m.species_id || m.species, m.species);
}
export function emblemFor(m, opts = {}) {
  const local = monName(m);
  const en = (m && (m.species || m.species_id)) || "";
  return emblemSvg(m, { label: local, mono: monogram(local, en, lang()), ...opts });
}
// Server numbers go into HTML only as real numbers.
const num = (x) => (Number.isFinite(Number(x)) ? Number(x) : 0);
const typePills = (types) => (types || []).map((ty) => typePill(ty, typeName(ty))).join("");
const errorText = (err) => {
  if (err instanceof ApiError) {
    if (err.code === "rate_limited") return t("err_rate_limited", { s: err.retryAfter || 60 });
    const key = `err_${err.code}`;
    const s = t(key);
    return s === key ? t("err_generic") : s;
  }
  return t("err_generic");
};
export function showError(err, retry) {
  $("alert-text").textContent = typeof err === "string" ? err : errorText(err);
  $("alert").classList.remove("hidden");
  $("alert-retry").classList.toggle("hidden", !retry);
  $("alert-retry").onclick = retry ? () => { hideError(); retry(); } : null;
}
export function hideError() { $("alert").classList.add("hidden"); }
export { errorText };

function savePrefs() {
  try { localStorage.setItem(PREFS_KEY, JSON.stringify({ opp: S.opp, sheet: S.sheet, sound: S.sound })); } catch { /* ignore */ }
}
function loadPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem(PREFS_KEY) || "{}");
    if (p.opp === "standard" || p.opp === "expert") S.opp = p.opp;
    if (p.sheet === "ots" || p.sheet === "cts") S.sheet = p.sheet;
    S.sound = !!p.sound;
  } catch { /* ignore */ }
}
export const soundOn = () => S.sound;

export function saveSession(battleId, token) {
  try { localStorage.setItem(SESSION_KEY, JSON.stringify({ battleId, token, api: API_BASE, savedAt: Date.now() })); } catch { /* ignore */ }
}
export function clearSession() { try { localStorage.removeItem(SESSION_KEY); } catch { /* ignore */ } }
function loadSession() {
  try {
    const s = JSON.parse(localStorage.getItem(SESSION_KEY) || "null");
    return s && (s.api || "") === API_BASE ? s : null;
  } catch { return null; }
}

/* ---------------- chrome ---------------- */
function applyChrome() {
  document.documentElement.lang = lang();
  $$("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $$("[data-i18n-label]").forEach((el) => { const s = t(el.dataset.i18nLabel); el.title = s; el.setAttribute("aria-label", s); });
  document.title = `${t("title")}`;
  $("brand-reg").textContent = code() ? t("regulation", { code: code() }) : "";
  $("hero-sub").textContent = t("heroSub", { code: code() });
  $("btn-change-team").textContent = `← ${t("changeTeam")}`;
  $("btn-sound").setAttribute("aria-pressed", String(S.sound));
  $("menu-sound").textContent = S.sound ? t("soundOn") : t("soundOff");
  renderRecordPill();
}
function renderRecordPill() {
  const lt = S.scoreboard && S.scoreboard.lifetime;
  if (!lt) { $("record-text").textContent = "—"; return; }
  const vars = { b: lt.bot_wins, p: lt.bot_losses };
  $("record-text").textContent = t("recordPill", vars);
  $("btn-records").title = t("recordPillTitle", vars);
}
function fillLangSelect() {
  $("lang").innerHTML = LANGS.map((l) => `<option value="${l.code}" ${l.code === lang() ? "selected" : ""}>${l.label}</option>`).join("");
}
async function loadDex(code) {
  if (!S.dexCache[code]) S.dexCache[code] = await api(`/api/dex?lang=${encodeURIComponent(code)}`);
  setDex(S.dexCache[code]);
}
async function changeLang(code) {
  setLang(code);
  try { await loadDex(code); } catch (err) { /* names fall back to English */ }
  applyChrome();
  rerender();
}

/* ---------------- team select ---------------- */
const models = () => (S.config && S.config.models) || [];
const modelFor = (kind) => models().find((m) => (m.kind || (m.search_enabled ? "expert" : "standard")) === kind);
const expertAvailable = () => { const m = modelFor("expert"); return !!m && m.available !== false; };
const teams = () => (S.config && S.config.pool_teams) || [];
const teamById = (id) => teams().find((x) => x.team_id === id);

function renderSelect() {
  const pool = teams();
  if (!pool.length) {
    $("team-grid").innerHTML = Array.from({ length: 8 }, () => `<div class="skeleton"></div>`).join("");
  } else {
    const a = pool[0], b = pool[Math.min(7, pool.length - 1)];
    $("hero-you").innerHTML = a.mons.slice(0, 3).map((m) => `<div>${emblemFor(m)}</div>`).join("");
    $("hero-bot").innerHTML = b.mons.slice(0, 3).map((m) => `<div>${emblemFor(m)}</div>`).join("");
    $("team-grid").innerHTML = pool.map(teamCard).join("");
  }
  $("teams").textContent = t("teamsHeading", { n: pool.length || 16, code: code() });
  if (S.sheet === "cts" && S.opp === "expert") S.opp = "standard";
  if (!expertAvailable() && S.opp === "expert") S.opp = "standard";
  $$("#seg-opp button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.val === S.opp)));
  $$("#seg-sheet button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.val === S.sheet)));
  const expertBtn = $q("#seg-opp [data-val='expert']");
  expertBtn.disabled = S.sheet === "cts" || !expertAvailable();
  const note = !expertAvailable() ? t("expertOff") : S.sheet === "cts" ? t("expertNeedsOpen") : "";
  $("expert-note").textContent = note;
  $("expert-note").classList.toggle("hidden", !note);
  renderLaunchBar();
}
function teamCard(tm) {
  const megas = tm.mons.filter((m) => m.mega).length;
  const sel = S.teamId === tm.team_id;
  return `<article class="team-card ${sel ? "selected" : ""}">
    <span class="check" aria-hidden="true">✓</span>
    <button class="select-area" type="button" data-team="${esc(tm.team_id)}" aria-pressed="${sel}">
      <span class="tc-player">${esc(tm.player || tm.name)}</span>
      <span class="tc-event"><span class="name" title="${esc(tm.tournament || "")}">${esc(tm.tournament || "")}</span>${tm.date ? `<span class="date-badge">${esc(tm.date)}</span>` : ""}</span>
      <span class="tc-mons">${tm.mons.map((m) => `<span class="tc-mon"><span class="em">${emblemFor(m)}</span><span>${esc(monName(m))}</span></span>`).join("")}</span>
    </button>
    <div class="tc-foot"><button class="link-btn" type="button" data-sets="${esc(tm.team_id)}">${t("viewSets")}</button>${megas ? `<span class="mega-tag">${t("megaCount", { n: megas })}</span>` : ""}</div>
  </article>`;
}
function setRows(m, showSet) {
  return `<div class="pick-card">${setInner(m, showSet)}</div>`;
}
export function setInner(m, showSet) {
  return `<div class="em">${emblemFor(m)}</div><div>
    <div class="pc-name">${esc(monName(m))}</div>
    <div class="pc-types">${typePills(m.types)}</div>
    ${showSet ? `<div class="pc-sub">${esc(gameName("items", m.item_id || m.item, m.item))} · ${esc(gameName("abilities", m.ability_id || m.ability, m.ability))}</div>
    <div class="pc-moves">${(m.move_ids || m.moves || []).map((mv, i) => {
      const info = S.dexCache[lang()] && S.dexCache[lang()].moves && S.dexCache[lang()].moves[mv];
      const col = info ? typeColor(info.type) : "var(--line)";
      return `<span style="--c:${col}">${esc(gameName("moves", mv, (m.moves || [])[i] || mv))}</span>`;
    }).join("")}</div>` : `<div class="pc-hidden">🔒 ${t("hiddenSet")}</div>`}
  </div>`;
}
function openSets(teamId) {
  const tm = teamById(teamId);
  if (!tm) return;
  const safe = (u) => (/^https?:\/\//i.test(String(u || "")) ? u : null);
  const link = safe(tm.pokepaste_url)
    ? `<a href="${esc(tm.pokepaste_url)}" target="_blank" rel="noopener noreferrer">${t("onPokepaste")} ↗</a>`
    : safe(tm.source_url) ? `<a href="${esc(tm.source_url)}" target="_blank" rel="noopener noreferrer">${t("sourcePage")} ↗</a>` : "";
  showModal(`<h2 id="modal-title">${esc(t("setsOf", { player: tm.player || tm.name }))}</h2>
    <p class="lede">${esc(tm.tournament || "")}${tm.date ? ` · ${esc(tm.date)}` : ""}${link ? ` · ${link}` : ""}</p>
    <div class="set-list">${tm.mons.map((m) => setRows(m, true)).join("")}</div>`);
}

function renderLaunchBar() {
  const bar = $("launch-bar");
  if (S.queue) {
    const q = S.queue;
    const msg = q.ready ? t("queueReady") : t("queuePos", { n: q.position, m: Math.max(1, Math.round((q.eta || 60) / 60)) });
    bar.innerHTML = `<div class="launch-summary"><b>${t("queueTitle")}</b><span>${esc(msg)}</span></div>
      <div class="queue"><button class="btn" type="button" id="btn-queue-leave">${t("queueLeave")}</button></div>`;
    bar.classList.remove("hidden");
    document.title = q.ready ? t("queueReady") : `#${q.position} · ${t("title")}`;
    return;
  }
  document.title = t("title");
  const tm = teamById(S.teamId);
  if (!tm) { bar.classList.add("hidden"); bar.innerHTML = ""; return; }
  bar.innerHTML = `<div class="launch-summary"><b>${esc(t("teamOf", { player: tm.player || tm.name }))}</b>
    <span>${t(S.sheet === "ots" ? "openShort" : "closedShort")} · ${t(S.opp === "expert" ? "expertShort" : "standardShort")}</span></div>
    <button class="btn primary lg" id="btn-start" type="button" ${S.busy ? "disabled" : ""}>${t("startBattle")}</button>`;
  bar.classList.remove("hidden");
}

/* ---------------- create + waiting line ---------------- */
function createBody(teamId) {
  const m = modelFor(S.opp) || modelFor("standard") || models()[0];
  const body = { team_id: teamId, sheet_mode: S.sheet };
  if (m) body.model_version = m.model_version;
  return body;
}
async function startBattle(teamId) {
  if (S.busy) return;
  S.busy = true; hideError(); renderLaunchBar();
  try {
    await createWith(createBody(teamId));
  } catch (err) {
    showError(err);
  } finally {
    S.busy = false; renderLaunchBar();
  }
}
async function createWith(body) {
  const res = await request("/api/battles", { method: "POST", body });
  if (res.status === 202 && res.data && res.data.queued) {
    enterQueue(res.data, body);
    return;
  }
  leaveQueueLocal();
  renderLaunchBar(); // resets the tab title from the waiting-line text
  onBattleCreated(res.data);
}
function enterQueue(info, body) {
  leaveQueueLocal();
  S.queue = { ticket: info.ticket, kind: info.kind, position: info.position, eta: info.eta_seconds, ready: false, body };
  renderLaunchBar();
  S.queue.timer = setInterval(pollQueue, 3000);
}
async function pollQueue() {
  const q = S.queue;
  if (!q) return;
  try {
    const info = await api(`/api/queue/${encodeURIComponent(q.ticket)}`);
    Object.assign(q, { position: info.position, eta: info.eta_seconds, ready: !!info.ready });
    renderLaunchBar();
    if (q.ready) {
      clearInterval(q.timer);
      await createWith({ ...q.body, ticket: q.ticket });
    }
  } catch (err) {
    leaveQueueLocal();
    renderLaunchBar();
    showError(err);
  }
}
function leaveQueueLocal() {
  if (S.queue && S.queue.timer) clearInterval(S.queue.timer);
  S.queue = null;
}
async function leaveQueue() {
  const q = S.queue;
  leaveQueueLocal();
  renderLaunchBar();
  if (q) { try { await request(`/api/queue/${encodeURIComponent(q.ticket)}`, { method: "DELETE" }); } catch { /* ignore */ } }
}
function onBattleCreated(res) {
  setPlayerToken(res.player_token);
  saveSession(res.battle.battle_id, res.player_token);
  $("resume-banner").classList.add("hidden");
  S.order = [];
  S.previewTab = "you";
  applyBattleState(res.battle);
}

/* ---------------- routing by battle state ---------------- */
export function applyBattleState(battle) {
  S.battle = battle;
  if (battle.phase === "preview" && battle.status === "active") {
    go("preview");
  } else {
    go("battle");
  }
}
function go(screen) {
  if (screen !== "battle" && S.screen === "battle") unmountBattle();
  S.screen = screen;
  for (const s of ["select", "preview", "battle"]) $(`screen-${s}`).classList.toggle("hidden", s !== screen);
  if (screen === "select") renderSelect();
  if (screen === "preview") renderPreview();
  if (screen === "battle") mountBattle($("screen-battle"), S.battle, battleContext);
  window.scrollTo({ top: 0 });
}
function rerender() {
  if (S.screen === "select") renderSelect();
  if (S.screen === "preview") renderPreview();
  if (S.screen === "battle") rerenderBattle();
}

/* ---------------- team preview ---------------- */
function renderPreview() {
  const b = S.battle;
  if (!b) return go("select");
  const you = b.human_team || [];
  const open = b.sheet_mode === "ots";
  $("faceoff").dataset.tab = S.previewTab;
  $$("[data-ptab]").forEach((x) => x.setAttribute("aria-selected", String(x.dataset.ptab === S.previewTab)));
  $("pick-you").innerHTML = you.map((m, i) => {
    const o = S.order.indexOf(i);
    const label = o < 0 ? "" : o < 2 ? `${t("lead")} ${o + 1}` : `${t("bench")} ${o - 1}`;
    return `<button type="button" class="pick-card" data-pick="${i}" ${o >= 0 ? `data-order="${o}" data-label="${esc(label)}"` : ""} aria-pressed="${o >= 0}">${setInner(m, true)}</button>`;
  }).join("");
  $("pick-bot").innerHTML = (b.opponent_sheet || []).map((m) => setRows(m, open)).join("");
  $("order-slots").innerHTML = [0, 1, 2, 3].map((k) => {
    const idx = S.order[k];
    const m = idx != null ? you[idx] : null;
    return `<div class="order-slot ${k < 2 ? "lead" : ""} ${m ? "filled" : ""}">${m ? `<div class="em">${emblemFor(m)}</div>` : k + 1}<span class="os-label">${k < 2 ? t("lead") : t("bench")}</span></div>`;
  }).join("");
  $("btn-go").disabled = S.order.length !== 4 || S.busy;
}
async function submitPreview() {
  if (S.order.length !== 4 || S.busy) return;
  S.busy = true; renderPreview();
  try {
    const next = await api(`/api/battles/${S.battle.battle_id}/action`, {
      method: "POST",
      body: { decision_id: S.battle.ui.decision_id, order: S.order.slice() },
      onBusy: () => toast(t("err_server_busy")),
    });
    S.introPending = true;
    applyBattleState(next);
  } catch (err) {
    showError(err);
  } finally {
    S.busy = false;
    if (S.screen === "preview") renderPreview();
  }
}
async function changeTeam() {
  // Leaving at team preview is not scored (preview_cancel), so this is not worded as a forfeit.
  if (S.busy) return; // the preview order is already on its way
  if (!(await confirmDialog(t("changeTeamConfirm"), { okLabel: t("changeTeam"), danger: false }))) return;
  if (S.busy || S.screen !== "preview") return;
  const ended = await forfeitCurrent({ cancelPreview: true });
  if (ended) go("select");
}
/** cancelPreview: only an unscored team-preview cancellation; the server refuses it once the battle started. */
export async function forfeitCurrent({ cancelPreview = false } = {}) {
  const b = S.battle;
  if (!b) return null;
  try {
    const ended = await api(`/api/battles/${b.battle_id}/forfeit`, { method: "POST", body: cancelPreview ? { cancel_preview: true } : {} });
    clearSession();
    refreshScoreboard();
    return ended;
  } catch (err) {
    if (cancelPreview && err instanceof ApiError && err.code === "stale_decision") {
      // The battle started meanwhile: show it instead of forfeiting it.
      try { applyBattleState(await api(`/api/battles/${encodeURIComponent(b.battle_id)}`)); } catch (e2) { showError(e2); }
      return null;
    }
    showError(err);
    return null;
  }
}

/* ---------------- resume ---------------- */
async function checkResume() {
  const saved = loadSession();
  if (!saved || !saved.battleId || !saved.token) return;
  setPlayerToken(saved.token);
  // A slow answer must not touch a newer battle the visitor started in the meantime.
  const stillCurrent = () => { const now = loadSession(); return !!now && now.battleId === saved.battleId && now.token === saved.token; };
  try {
    const b = await api(`/api/battles/${encodeURIComponent(saved.battleId)}`, { headers: { "X-Player-Token": saved.token } });
    if (!stillCurrent() || S.screen !== "select") return;
    if (b.status !== "active") { clearSession(); setPlayerToken(null); return; }
    S.battle = b;
    $("resume-text").textContent = t("resumeTitle", { n: Math.max(1, b.turn || 1) });
    $("resume-banner").classList.remove("hidden");
  } catch (err) {
    if (!stillCurrent()) return;
    if (err instanceof ApiError && ["battle_not_found", "invalid_token"].includes(err.code)) {
      clearSession();
      setPlayerToken(null);
      return;
    }
    showError(err, () => { hideError(); checkResume(); });
  }
}

/* ---------------- scoreboard + modals ---------------- */
export async function refreshScoreboard() {
  try { S.scoreboard = await api("/api/scoreboard"); renderRecordPill(); } catch { /* keep old */ }
}
async function openRecords() {
  await refreshScoreboard();
  const sb = S.scoreboard;
  if (!sb) return showModal(`<h2 id="modal-title">${t("records")}</h2><p class="lede">${t("err_unreachable")}</p>`);
  const lt = sb.lifetime;
  const kindOf = (mv) => { const m = models().find((x) => x.model_version === mv); return m ? (m.kind || (m.search_enabled ? "expert" : "standard")) : (String(mv).endsWith("_search") ? "expert" : "standard"); };
  const rows = (sb.by_version_and_sheet || []).filter((r) => r.adjudicated_human_games > 0);
  const scoring = (S.config && (S.config.scoring || S.config.disconnect_policy)) || {};
  const grace = Math.round((scoring.reconnect_grace_seconds || 180) / 60);
  const idle = Math.round((scoring.abandon_timeout_seconds || 300) / 60);
  const recent = (sb.recent_matches || []).filter((r) => r.scored).slice(0, 10);
  const resWord = (r) => r.terminal_reason === "human_forfeit" ? t("r_forfeit") : r.winner === "human" ? t("r_playerWon") : r.winner === "bot" ? t("r_botWon") : t("r_draw");
  showModal(`<h2 id="modal-title">${t("records")}</h2><p class="lede">${t("recordsLede")}</p>
    <div class="big-record"><div class="bot"><b>${num(lt.bot_wins)}</b><small>${t("bot")}</small></div><div><small>${t("draws")} ${num(lt.draws)}</small></div><div class="players"><b>${num(lt.bot_losses)}</b><small>${t("players")}</small></div></div>
    ${rows.length ? `<table class="rec-table"><thead><tr><th>${t("opponent")}</th><th>${t("sheets")}</th><th>${t("games")}</th><th>${t("botWinRate")}</th></tr></thead><tbody>
      ${rows.map((r) => `<tr><td>${t(kindOf(r.model_version) === "expert" ? "expertShort" : "standardShort")}</td><td>${t(r.sheet_mode === "ots" ? "openShort" : "closedShort")}</td><td class="tnum">${num(r.adjudicated_human_games)}</td>
        <td><div style="display:flex;gap:8px;align-items:center"><div class="bar"><i style="width:${Math.round(100 * num(r.bot_win_rate))}%"></i></div><span class="tnum">${Math.round(100 * num(r.bot_win_rate))}%</span></div></td></tr>`).join("")}
    </tbody></table>` : `<p class="lede">${t("noGames")}</p>`}
    ${recent.length ? `<h3 style="font-size:15px;margin:14px 0 6px">${t("recent")}</h3><table class="rec-table"><tbody>
      ${recent.map((r) => `<tr><td>${esc(new Date(num(r.recorded_at) * 1000).toLocaleDateString(lang()))}</td><td>${t(kindOf(r.model_version) === "expert" ? "expertShort" : "standardShort")} · ${t(r.sheet_mode === "ots" ? "openShort" : "closedShort")}</td><td>${resWord(r)}</td><td class="tnum">${t("turn", { n: num(r.turns) })}</td></tr>`).join("")}
    </tbody></table>` : ""}
    <details class="rules"><summary>${t("rules")}</summary><p>${t("rulesText", { grace, idle })}</p></details>`);
}
function openHowTo() {
  showModal(`<h2 id="modal-title">${t("howTo")}</h2><ol class="howto-steps">${[1, 2, 3, 4].map((i) => `<li><div><b>${t(`how${i}t`)}</b><span>${t(`how${i}`)}</span></div></li>`).join("")}</ol>`);
}

/* ---------------- battle context passed to battle.js ---------------- */
const battleContext = {
  get sheetLabel() { return t(S.battle && S.battle.sheet_mode === "cts" ? "closedShort" : "openShort"); },
  get oppLabel() { return t(S.battle && S.battle.model_kind === "expert" ? "expertShort" : "standardShort"); },
  soundOn,
  consumeIntro: () => { const v = !!S.introPending; S.introPending = false; return v; },
  showError, hideError, errorText,
  saveSession, clearSession, refreshScoreboard,
  record: () => S.scoreboard && S.scoreboard.lifetime,
  setBattle: (b) => { S.battle = b; },
  rematch: async () => {
    const teamId = S.battle && S.battle.human_team_id;
    clearSession(); setPlayerToken(null);
    S.teamId = teamId || null;
    go("select");
    if (teamId) await startBattle(teamId);
  },
  anotherTeam: () => { clearSession(); setPlayerToken(null); S.teamId = null; go("select"); },
};

/* ---------------- events ---------------- */
function wire() {
  document.addEventListener("click", async (e) => {
    const el = e.target.closest("button, a[href='#teams']");
    if (!el) return;
    if (el.dataset.sets) { openSets(el.dataset.sets); return; }
    if (el.dataset.team) { S.teamId = S.teamId === el.dataset.team ? null : el.dataset.team; renderSelect(); return; }
    if (el.closest("#seg-opp") && !el.disabled) { S.opp = el.dataset.val; savePrefs(); renderSelect(); return; }
    if (el.closest("#seg-sheet")) { S.sheet = el.dataset.val; savePrefs(); renderSelect(); return; }
    if (el.dataset.pick != null) {
      const i = Number(el.dataset.pick), k = S.order.indexOf(i);
      if (k >= 0) S.order.splice(k, 1); else if (S.order.length < 4) S.order.push(i);
      renderPreview(); return;
    }
    if (el.dataset.ptab) { S.previewTab = el.dataset.ptab; renderPreview(); return; }
    if (el.dataset.menu) {
      $("menu-pop").classList.add("hidden"); $("btn-menu").setAttribute("aria-expanded", "false");
      if (el.dataset.menu === "howto") openHowTo();
      if (el.dataset.menu === "records") openRecords();
      if (el.dataset.menu === "sound") toggleSound();
      return;
    }
    switch (el.id) {
      case "btn-home": if (S.screen !== "battle") go("select"); break;
      case "btn-quick": {
        const pool = teams();
        if (pool.length) { S.teamId = pool[Math.floor(Math.random() * pool.length)].team_id; renderSelect(); startBattle(S.teamId); }
        break;
      }
      case "btn-start": if (S.teamId) startBattle(S.teamId); break;
      case "btn-queue-leave": leaveQueue(); break;
      case "btn-autopick": S.order = [0, 1, 2, 3]; renderPreview(); break;
      case "btn-reset": S.order = []; renderPreview(); break;
      case "btn-go": submitPreview(); break;
      case "btn-change-team": changeTeam(); break;
      case "btn-records": openRecords(); break;
      case "btn-howto": openHowTo(); break;
      case "btn-sound": toggleSound(); break;
      case "btn-menu": {
        const open = $("menu-pop").classList.toggle("hidden") === false;
        el.setAttribute("aria-expanded", String(open));
        break;
      }
      case "modal-close": hideModal(); break;
      case "btn-resume": $("resume-banner").classList.add("hidden"); applyBattleState(S.battle); break;
      case "btn-resume-forfeit":
        if (await confirmDialog(t("forfeitStartOverConfirm"))) {
          await forfeitCurrent();
          $("resume-banner").classList.add("hidden");
          setPlayerToken(null);
        }
        break;
    }
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#menu-pop, #btn-menu")) { $("menu-pop").classList.add("hidden"); $("btn-menu").setAttribute("aria-expanded", "false"); }
  }, true);
  $("lang").addEventListener("change", (e) => changeLang(e.target.value));
}
function toggleSound() {
  S.sound = !S.sound;
  savePrefs();
  applyChrome();
}

/* ---------------- boot ---------------- */
async function loadData() {
  try {
    const [cfg, sb] = await Promise.all([api("/api/config"), api("/api/scoreboard"), loadDex(getLang())]);
    S.config = cfg;
    S.scoreboard = sb;
  } catch (err) {
    showError(err, () => loadData());
    return;
  }
  hideError();
  applyChrome();
  renderSelect();
  await checkResume();
}
function boot() {
  loadPrefs();
  setLang(detectLang());
  fillLangSelect();
  applyChrome();
  wire();
  renderSelect();
  loadData();
}
boot();
