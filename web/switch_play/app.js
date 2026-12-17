// Switch Play window: the game video plus everything the bot, the damage calc and the Battle Helper know.
// Polls the advisor (same process that serves this page). Never draws over the video.

import { esc, fetchJSON, hydrateIcons, icon, iconUrl, pct, range, toId } from './util.js';
import { VideoStage } from './video.js';
import { GameAudio } from './audio.js';
import { FixPanels } from './fix.js';

const POLL_MS = 300;
const OFFLINE_AFTER_MS = 2500;
const STOPPED_AFTER_MS = 45000;
const PENDING_FIX_AFTER_MS = 2000;
const DECISION_SCREENS = ['TURN_DECISION', 'MOVE_SELECTION', 'TARGET_SELECTION', 'PARTY_SCREEN', 'FORCE_SWITCH'];
const SLOT = ['left', 'right'];
const STATUS = { brn: 'Burned', par: 'Paralyzed', slp: 'Asleep', frz: 'Frozen', psn: 'Poisoned', tox: 'Badly poisoned' };
const STAT = { atk: 'Atk', def: 'Def', spa: 'SpA', spd: 'SpD', spe: 'Spe', accuracy: 'Acc', evasion: 'Eva' };
const WEATHER = { snow: ['snow', 'Snow'], sunnyday: ['sun', 'Sun'], raindance: ['rain', 'Rain'], sandstorm: ['sand', 'Sandstorm'] };

const $ = (id) => document.getElementById(id);
const S = {
  state: null, catalog: {}, catalogTeam: null, helper: null, helperFp: '', helperBusy: false,
  lastOk: 0, everOk: false, lastRec: null, lastRecBattle: null, maxTurn: {}, endedBattle: null,
  userTab: 'damage', inspect: null, inspectPinned: false, inspectRev: null, inspectFull: false,
  openAlt: -1, pendingSince: 0, pendingKey: '', lastBoardAt: 0, theater: false,
};

const video = new VideoStage({ video: $('video'), relay: $('relay'), msg: $('stageMsg') });
const audio = new GameAudio($('gameAudio'));
const fixes = new FixPanels({
  el: $('panel'),
  app: {
    state: () => S.state,
    catalog: () => S.catalog,
    helper: () => helperView(),
    applyState: (s) => { applyState(s); render(); },
    toast: (m, err) => toast(m, err),
  },
});

// ---------------------------------------------------------------- data
async function poll() {
  try {
    const r = await fetchJSON('/api/state', { timeoutMs: 2000 });
    if (r.status === 200 && r.body) {
      const wasOffline = offlineMs() > OFFLINE_AFTER_MS;
      S.lastOk = Date.now();
      S.everOk = true;
      applyState(r.body);
      if (wasOffline) { video.reconnect(); audio.reconnect(); } // a relay stream that ended cleanly keeps its last frame
      await Promise.all([maybeCatalog(), maybeHelper()]);
    }
  } catch (_) { /* offline: rendered below */ }
  render();
  setTimeout(poll, POLL_MS);
}

function applyState(s) {
  const prev = S.state;
  S.state = s;
  const pid = s.switch_play && s.switch_play.advisor_pid;
  if (pid && S.advisorPid && pid !== S.advisorPid) {
    // A new advisor process restarts battle numbering: drop everything tied to the old one.
    Object.assign(S, { helper: null, helperFp: '', lastRec: null, lastRecBattle: null, endedBattle: null,
      maxTurn: {}, inspect: null });
    video.reconnect();
    audio.reconnect();
  }
  if (pid) S.advisorPid = pid;
  const mem = s.memory || {};
  const b = mem.battle_index;
  if (prev && prev.memory && prev.memory.battle_index !== b) {
    S.lastRec = null;
    S.inspect = null;
  }
  if (s.recommendation && s.advice_status === 'ready') {
    S.lastRec = s.recommendation;
    S.lastRecBattle = b;
  }
  if (s.physical_screen === 'RESULTS' ||
      (s.advice_status === 'expired' && S.lastRec?.phase !== 'TEAM_PREVIEW')) S.lastRec = null;
  if (mem.in_battle && Number.isFinite(mem.turn)) S.maxTurn[b] = Math.max(S.maxTurn[b] || 0, mem.turn);
  if (s.physical_screen === 'RESULTS') S.endedBattle = b;
  // A decision screen in the same battle means the results screen was a misread: the battle goes on.
  else if (S.endedBattle === b && DECISION_SCREENS.includes(s.physical_screen)) S.endedBattle = null;
  const screen = s.physical_screen || s.ui_state;
  if (!['NO_SIGNAL', 'IDLE_SIGNAL', 'STARTING'].includes(s.ui_state) && screen !== 'UNKNOWN') S.lastBoardAt = Date.now();
}

async function maybeCatalog() {
  const team = (S.state.memory || {}).active_team_id || '';
  if (S.catalogTeam === team && S.catalog.species) return;
  try {
    const r = await fetchJSON('/api/catalog', { timeoutMs: 4000 });
    if (r.status === 200 && r.body) { S.catalog = r.body; S.catalogTeam = team; }
  } catch (_) { /* retry next poll */ }
}

async function maybeHelper() {
  const sp = S.state.switch_play || {};
  const fp = sp.helper_fingerprint;
  if (!fp || fp === S.helperFp || S.helperBusy) return;
  S.helperBusy = true;
  const advisor = S.advisorPid;
  try {
    const r = await fetchJSON(`/api/switch_play/helper?since=${encodeURIComponent(S.helperFp)}`, { timeoutMs: 4000 });
    if (advisor !== S.advisorPid) return; // answered by an advisor that has since been replaced
    if (r.status === 200 && r.body) { S.helper = r.body; S.helperFp = r.body.fingerprint || fp; }
    else if (r.status === 304) S.helperFp = fp;
    else if (r.status === 503) { S.helper = null; S.helperFp = fp; }
  } catch (_) { /* retry next poll */ } finally { S.helperBusy = false; }
}

// ---------------------------------------------------------------- derived
function mem() { return (S.state && S.state.memory) || {}; }
// Ranked Singles: one Pokémon per side; yours is own slot 0, theirs opp slot 1 (the plate positions).
function isSingles() { const st = S.state || {}; return (st.battle_format || mem().battle_format) === 'singles'; }
// The state machine keeps in_battle (and the last board) until the next team preview; after the results
// screen the window treats the battle as over.
function inBattle() { const m = mem(); return Boolean(m.in_battle) && S.endedBattle !== m.battle_index; }
function offlineMs() { return S.everOk ? Date.now() - S.lastOk : 0; }
// From locking in the team until the first turn the screen reader flips between ANIMATION and UNKNOWN on
// the waiting screens (44 flips before turn 1 in one 2026-12-07 battle). Hold one steady "battle starting"
// view meanwhile: the team pick stays up, the dock keeps their team.
function battleStarting() {
  const st = S.state || {};
  const m = mem();
  return Boolean(S.lastRec) && S.lastRec.phase === 'TEAM_PREVIEW' && S.lastRecBattle === m.battle_index
    && st.physical_screen !== 'TEAM_PREVIEW' && !DECISION_SCREENS.includes(st.physical_screen)
    && S.endedBattle !== m.battle_index;
}
function isPreview() {
  const st = S.state || {};
  if (st.physical_screen === 'TEAM_PREVIEW' || battleStarting()) return true;
  const m = mem();
  const h = helperView();
  return !inBattle() && Boolean(h) && h.mode === 'preview';
}
// Helper data for the battle on screen only: the advisor publishes the board and the helper fingerprint
// separately, and a failed fetch keeps the previous view.
function helperView() {
  const h = S.helper;
  return h && h.battle_index === mem().battle_index ? h : null;
}
function helperOk() {
  const dmg = S.state && S.state.damage;
  if (dmg && dmg.available === false) return false;
  if (!S.helper) return false;
  const h = helperView();
  if (!h) return true; // catching up with a new battle
  if (h.error) return false;
  // An empty view (mode "none") means nothing to show yet, not an engine failure.
  return h.mode === 'none' || h.available !== false;
}

function phaseInfo() {
  const st = S.state;
  if (!st) return { label: 'Connecting…', tone: 'wait' };
  const off = offlineMs();
  if (off > OFFLINE_AFTER_MS) return { label: `Bot offline: reconnecting… (${Math.round(off / 1000)} s)`, tone: 'bad' };
  const ui = st.ui_state;
  if (ui === 'STARTING') return { label: 'Starting…', tone: 'wait' };
  if (ui === 'NO_SIGNAL') return { label: 'No video', tone: 'bad' };
  if (ui === 'IDLE_SIGNAL') return { label: video.setSignal(ui) ? 'Blank video' : 'Waiting for video…', tone: 'wait' };
  video.setSignal(ui);
  if (battleStarting()) return { label: 'Battle starting', tone: 'ok' };
  const scr = st.physical_screen || ui;
  const why = st.choice_reason;
  const m = mem();
  const map = {
    TEAM_PREVIEW: 'Team preview', TURN_DECISION: 'Your move', MOVE_SELECTION: 'Choosing a move',
    TARGET_SELECTION: 'Choosing a target', ANIMATION: 'Turn in progress', RESULTS: 'Battle over',
    LOADING: 'Loading…', BATTLE_INTRO: 'Battle starting', FORCE_SWITCH: 'Choose a replacement', IDLE: 'Waiting for a battle',
  };
  let label = map[scr];
  if (scr === 'PARTY_SCREEN') label = why === 'FORCE_SWITCH' ? 'Choose a replacement' : 'Switch menu';
  if (!label) label = inBattle() ? 'Battle in progress' : 'Waiting for a battle';
  return { label, tone: 'ok' };
}

// ---------------------------------------------------------------- render
function render() {
  renderTop();
  renderBot();
  renderBanner();
  renderSpeed();
  renderTabs();
  renderDock();
  renderInspect();
  renderDiag();
  fixes.refresh();
  if (S.state && S.state.switch_play) {
    video.configure(S.state.switch_play.video);
    audio.configure((S.state.switch_play.video || {}).mode);
  }
  renderSound();
}

function renderTop() {
  const ph = phaseInfo();
  const dot = $('statusDot');
  dot.className = `dot dot-${ph.tone}`;
  $('phaseLabel').textContent = ph.label;
  const m = mem();
  $('turnLabel').textContent = S.state && m.battle_index ? `Battle ${m.battle_index}${inBattle() && m.turn ? ` · Turn ${m.turn}` : ''}` : '';

  // field chips (only during a battle: the board keeps the last battle's field until the next preview)
  const ov = m.manual_overrides || {};
  const chips = [];
  const live = inBattle();
  const w = live ? toId(m.weather) : '';
  if (w && WEATHER[w]) chips.push(chip(WEATHER[w][0], WEATHER[w][1], ov.weather !== undefined));
  if (live && m.terrain) chips.push(chip('terrain', esc(String(m.terrain).replace(' Terrain', '')), ov.terrain !== undefined));
  if (live && m.trick_room) chips.push(`<button class="chip chip-tr${ov.trick_room !== undefined ? ' fixed' : ''}" data-fix="field">${icon('clock')}Trick Room</button>`);
  (live ? m.own_side_conditions || [] : []).forEach((c) => chips.push(chip(sideIcon(c), `<span class="side">Your</span> ${esc(c)}`, ov.own_side_conditions !== undefined, true)));
  (live ? m.opp_side_conditions || [] : []).forEach((c) => chips.push(chip(sideIcon(c), `<span class="side">Their</span> ${esc(c)}`, false, true)));
  chips.push(`<button class="chip chip-add" data-fix="field">${icon('plus')}Field</button>`);
  setHTML($('fieldChips'), chips.join(''));

  // mega
  const mega = $('megaPill');
  if (inBattle() || (S.state && S.state.physical_screen === 'TEAM_PREVIEW') || battleStarting()) {
    mega.hidden = false;
    mega.className = `pill ${m.own_mega_used ? 'pill-quiet' : 'pill-mega'}`;
    mega.textContent = m.own_mega_used ? 'Mega used' : 'Mega ready';
  } else mega.hidden = true;

  // team selector
  const sel = $('teamSelect');
  const pool = S.catalog.team_pool || [];
  if (pool.length > 1) {
    const sig = pool.map((t) => t.team_id).join('|') + '#' + (S.catalog.active_team_id || '');
    if (sel.dataset.sig !== sig && document.activeElement !== sel) {
      sel.innerHTML = pool.map((t) => `<option value="${esc(t.team_id)}"${t.team_id === S.catalog.active_team_id ? ' selected' : ''}>${esc((t.species || []).slice(0, 3).join(' / '))}${(t.species || []).length > 3 ? ' …' : ''}</option>`).join('');
      sel.dataset.sig = sig;
    }
    sel.hidden = false;
  } else sel.hidden = true;

  // opponent's six (in battle only: at team preview the dock shows them)
  const six = $('oppSix');
  const team = m.enemy_team || [];
  if (isPreview() || !team.length || !live) setHTML(six, '');
  else {
    const active = new Set((m.opp_slots || []).filter((s) => s.species_id && s.status !== 'CONFIRMED_VACANT').map((s) => s.species_id));
    setHTML(six, team.map((e, i) => {
      if (!e.species_id || e.species_id === 'unknown') return `<button class="mini unread" data-inspect="scout:${i}" title="Not read yet">?</button>`;
      const cls = ['mini', e.fainted ? 'fainted' : '', active.has(e.species_id) ? 'active' : ''].join(' ');
      return `<button class="${cls}" data-inspect="scout:${i}" title="${esc(e.species)}${e.fainted ? ' (fainted)' : ''}"><img src="${iconUrl(e.species_id)}" alt="${esc(e.species)}"></button>`;
    }).join(''));
  }

  // fixes chip
  const n = Object.keys(m.manual_overrides || {}).length;
  const fc = $('fixesChip');
  fc.hidden = !n;
  if (n && fc.dataset.armed !== '1') fc.textContent = `${n} fix${n === 1 ? '' : 'es'} ✕`;
}

function chip(ico, html, fixed, isSide = false) {
  return `<button class="chip${fixed ? ' fixed' : ''}" data-fix="field" title="${isSide ? 'Side condition' : 'Field'} (click to fix)">${icon(ico)}${html}</button>`;
}
function sideIcon(c) { return /tailwind/i.test(c) ? 'wind' : 'shield'; }

// ---------- bot play ----------
function renderBot() {
  const el = $('bot');
  const st = S.state;
  const m = mem();
  if (!st || st.ui_state === 'STARTING') { setHTML(el, botStarting()); return; }
  if (offlineMs() > STOPPED_AFTER_MS) {
    setHTML(el, `<div class="head"><h2>Bot play</h2></div><div class="banner banner-red">The bot stopped. Close this window and run start_switch_play again.</div>`);
    return;
  }
  const scr = st.physical_screen;
  const adv = st.advice_status;
  const rec = st.recommendation;
  const decision = phaseInfo().label;
  if (offlineMs() > OFFLINE_AFTER_MS) {
    // The last answer may no longer match the game: never show it at full strength.
    if (rec && rec.ok) setHTML(el, botPlays(rec, { decision: 'Last play', dim: true, note: 'Bot offline: reconnecting… This play may be out of date.' }));
    else setHTML(el, '<div class="head"><h2>Bot play</h2></div><div class="note">Bot offline: reconnecting…</div>');
    return;
  }
  if (rec && rec.ok && adv === 'ready') {
    S.pendingSince = 0;
    setHTML(el, botPlays(rec, { decision, dim: false }));
    return;
  }
  if (adv === 'pending') {
    const key = `${st.pending_reason}|${st.decision_rev}`;
    if (S.pendingKey !== key) { S.pendingKey = key; S.pendingSince = Date.now(); }
    setHTML(el, botPending(st.pending_reason, Date.now() - S.pendingSince > PENDING_FIX_AFTER_MS));
    return;
  }
  S.pendingSince = 0;
  const sameBattle = S.lastRec && S.lastRecBattle === m.battle_index;
  if (battleStarting()) {
    setHTML(el, botPlays(S.lastRec, { decision: 'Your team', dim: true, note: 'Team locked in. The first play appears when the battle starts.' }));
    return;
  }
  if (scr === 'ANIMATION' && sameBattle) {
    setHTML(el, botPlays(S.lastRec, { decision: 'This turn', dim: true, note: 'Turn in progress. The next play appears at your next decision.' }));
    return;
  }
  if (scr === 'RESULTS' || S.endedBattle === m.battle_index) {
    const turns = S.maxTurn[m.battle_index];
    setHTML(el, `<div class="head"><h2>Bot play</h2></div>
      <div class="note"><b>Battle ${esc(m.battle_index)} ended${turns ? ` · ${turns} turns` : ''}.</b></div>
      <div class="note">Closing this window stops the bot. OBS stays open.</div>`);
    return;
  }
  if (adv === 'expired' && sameBattle && inBattle()) {
    setHTML(el, botPlays(S.lastRec, { decision, dim: true, note: 'Out of date: the board changed. New play coming.' }));
    return;
  }
  if (st.ui_state === 'IDLE_SIGNAL' || st.ui_state === 'NO_SIGNAL') {
    setHTML(el, `<div class="head"><h2>Bot play</h2></div><div class="note">The bot needs the game picture. ${st.ui_state === 'NO_SIGNAL'
      ? 'In OBS, click Start Virtual Camera.' : 'The picture is blank: is the Switch awake and the capture card plugged in?'}</div>`);
    return;
  }
  setHTML(el, `<div class="head"><h2>Bot play</h2></div>
    <div class="note">${inBattle() ? 'Waiting for your next decision…' : "The bot's play appears at team preview and on every turn."}</div>
    ${!inBattle() ? '<div class="note">Closing this window stops the bot. OBS stays open.</div>' : ''}
    ${!inBattle() && relayInsteadOfCamera() ? '<div class="note">Video: 30 fps relay. Camera access is not allowed for this window yet: close it and start it again with start_switch_play, which allows it.</div>' : ''}`);
}

function relayInsteadOfCamera() {
  const v = video.stats;
  return v.mode === 'camera' && v.source === 'relay';
}

function botStarting() {
  const v = video.stats;
  const dmg = S.state && S.state.damage;
  const item = (ok, label, wait) => `<li class="${ok ? 'ok' : 'wait'}">${ok ? '✓' : '…'} ${label}${!ok && wait ? ` <span class="muted">${wait}</span>` : ''}</li>`;
  return `<div class="head"><h2>Bot play</h2><span class="dec">Starting</span></div>
    <ul class="checklist">
      ${item(v.source !== 'none', `Video${v.source === 'relay' ? ' (relay)' : ''}`, 'waiting for OBS Virtual Camera')}
      ${item(Boolean(S.state), 'Bot', 'loading')}
      ${item(dmg ? dmg.available !== false : Boolean(S.helper), 'Damage engine', 'starts with the first battle')}
    </ul>`;
}

function botPending(reason, showFix) {
  const map = {
    waiting_for_opponent_roster: ["Waiting to read the opponent's team… (stay on team preview)", 'all'],
    waiting_for_both_ally_slots: ['Waiting to see both of your Pokémon… (the battle menu shows them)', 'own:0'],
    waiting_for_ally_slot_confirmation: ['Waiting to see both of your Pokémon… (the battle menu shows them)', 'own:0'],
    waiting_for_opponent_slots: ['Waiting to see both opposing Pokémon…', 'opp:0'],
  };
  const [text, target] = map[reason] || ['Waiting for the next decision…', 'all'];
  return `<div class="head"><h2>Bot play</h2><span class="dec">${esc(phaseInfo().label)}</span></div>
    <div class="note">${esc(text)}</div>
    ${showFix ? `<button class="btn btn-sm" data-fixgo="${target}">${icon('wrench')}Fix</button>` : ''}`;
}

function parseCandidate(cand, phase) {
  const cmd = String(cand.command || '');
  const human = String(cand.human || '');
  if (cmd.startsWith('team ')) {
    const [lead, back] = human.split('  |  ');
    return { team: true, lines: [lead && lead.replace(/^Leads?: /, 'Lead '), back && back.replace(/^Back: /, 'Back ')].filter(Boolean) };
  }
  const parts = cmd.split(',').map((p) => p.trim());
  const hparts = human.split('  |  ');
  const forced = phase === 'FORCE_SWITCH';
  const slots = [];
  let h = 0;
  parts.forEach((p, i) => {
    if (forced && p.startsWith('pass')) return;
    const text = hparts[h++] || p;
    const colon = text.indexOf(': ');
    let actor = colon > 0 ? text.slice(0, colon) : '';
    let rest = colon > 0 ? text.slice(colon + 2) : text;
    if (text.startsWith('Switch in: ')) { actor = ''; rest = text; }
    const mega = rest.includes('[MEGA] ');
    rest = rest.replace('[MEGA] ', '');
    let move;
    let target = '';
    if (/^Switch → /.test(rest)) move = `Switch to ${rest.slice('Switch → '.length)}`;
    else if (/^Switch in: /.test(rest)) move = `Send in ${rest.slice('Switch in: '.length)}`;
    else [move, target = ''] = rest.split(' → ');
    slots.push({ slot: i, actor: /^Slot \d$/.test(actor) ? '' : actor, mega, move, target, pass: /^pass$/i.test(move.trim()) });
  });
  return { team: false, slots };
}

function targetSide(name) {
  const m = mem();
  const i = (m.opp_slots || []).findIndex((s) => s.species && s.species === name);
  if (i >= 0) return isSingles() ? '' : `their ${SLOT[i]}`;
  if ((m.own_slots || []).some((s) => s.species === name)) return 'your partner';
  return '';
}

function dmgChips(cand, slot) {
  const notes = (cand.damage_notes || []).filter((n) => n.slot === slot);
  const out = [];
  notes.forEach((n) => (n.targets || []).forEach((t) => {
    if (t.status_move) return;
    out.push(t.immune ? `<span>→ ${esc(t.target)} <b>Immune</b></span>`
      : `<span>→ ${esc(t.target)} <span class="pct">${range(t.min_pct, t.max_pct)}</span>${t.ko ? ` ${koPill(t.ko)}` : ''}</span>`);
  }));
  return out.length ? `<div class="dmg-chips">${out.join('')}</div>` : '';
}

function koPill(ko) {
  const k = String(ko || '');
  if (!k || k === '—' || k === 'Status') return '';
  const cls = /OHKO/.test(k) ? 'ko-strong' : /2HKO/.test(k) ? 'ko-mid' : 'ko-none';
  return `<span class="ko ${cls}">${esc(k)}</span>`;
}

function slotWho(s, phase) {
  if (isSingles()) return s.actor ? esc(s.actor) : (phase === 'FORCE_SWITCH' ? 'Replacement' : 'Your Pokémon');
  if (phase === 'FORCE_SWITCH' || !s.actor) return s.actor ? esc(s.actor) : (phase === 'FORCE_SWITCH' ? `Replace ${SLOT[s.slot]}` : `${cap(SLOT[s.slot])}`);
  return `${cap(SLOT[s.slot])} · ${esc(s.actor)}`;
}
function cap(s) { return s.charAt(0).toUpperCase() + s.slice(1); }

function actionHtml(s, phase) {
  if (s.pass) return `<div class="act muted"><div class="who">${slotWho(s, phase)}</div><div class="what">No action (slot empty)</div></div>`;
  const side = s.target ? targetSide(s.target) : '';
  const move = esc(s.move);
  return `<div class="act"><div class="who">${slotWho(s, phase)}</div>
    <div class="what">${s.mega ? '<span class="pill pill-mega">MEGA</span>' : ''}${move}${s.target ? ` <span class="tgt">→ ${esc(s.target)}${side ? ` (${side})` : ''}</span>` : ''}</div></div>`;
}

function compactText(cand, phase) {
  const p = parseCandidate(cand, phase);
  if (p.team) return esc(p.lines.join(' · '));
  return p.slots.filter((s) => !s.pass).map((s) => `${s.mega ? '<span class="pill pill-mega">MEGA</span> ' : ''}${esc(s.actor ? `${s.actor} ` : '')}${esc(s.move)}${s.target ? ` → ${esc(s.target)}` : ''}`).join(' · ') || 'No action';
}

function botPlays(rec, { decision, dim, note }) {
  const phase = rec.phase;
  const cands = rec.candidates || [];
  const top = cands[0];
  const win = Number(rec.win_prob_pct);
  let body = '';
  if (top) {
    const p = parseCandidate(top, phase);
    const acts = p.team
      ? p.lines.map((l) => `<div class="act"><div class="what">${esc(l)}</div></div>`).join('')
      : p.slots.map((s) => actionHtml(s, phase) + (s.pass ? '' : dmgChips(top, s.slot))).join('');
    const warns = (top.protect_warnings || []).map((w) => `<div class="warn">${icon('warn')}<span>${esc(w.species)}: ${w.attempt === 2 ? 'second' : w.attempt === 3 ? 'third' : `#${w.attempt}`} ${esc(w.move)} in a row works only about ${Math.round(w.success_pct)}% of the time.</span></div>`).join('');
    const alt = rec.non_protect_alternative;
    const altHtml = alt && top.protect_warnings ? `<div class="alt"><div class="alt-row open" data-alt="np"><span class="n">↳</span><span class="t"><b>Without Protect</b> · ${compactText(alt, phase)}</span><span class="p num">${pct(alt.prob * 100)}</span></div></div>` : '';
    body += `<div class="play1"><div class="p-head"><span>Top play</span><b class="num">${pct(top.prob * 100)}</b></div>${acts}${warns}${altHtml}</div>`;
  }
  const rest = cands.slice(1, 3).map((c, i) => {
    const open = S.openAlt === i + 1;
    let detail = '';
    if (open) {
      const p = parseCandidate(c, phase);
      detail = p.team ? '' : `<div class="alt-detail">${p.slots.map((s) => dmgChips(c, s.slot)).join('')}</div>`;
    }
    return `<div class="alt-row${open ? ' open' : ''}" data-alt="${i + 1}"><span class="n">${i + 2}</span><span class="t">${compactText(c, phase)}</span><span class="p num">${pct(c.prob * 100)}</span>${detail}</div>`;
  }).join('');
  const winHtml = Number.isFinite(win) && !dim ? `<div class="win">Win <b class="num">${Math.round(win)}%</b><span class="bar"><i style="width:${Math.max(0, Math.min(100, win))}%"></i></span></div>` : '';
  return `<div class="head"><h2>Bot play</h2><span class="dec">${esc(decision)}</span>${winHtml}</div>
    ${note ? `<div class="note">${esc(note)}</div>` : ''}
    <div class="${dim ? 'dimmed' : ''}">${body}${rest ? `<div class="alts">${rest}</div>` : ''}</div>`;
}

// ---------- helper banner ----------
function renderBanner() {
  const el = $('helperBanner');
  const st = S.state;
  const m = mem();
  const rail = $('rail');
  const videoLost = st && ['NO_SIGNAL', 'IDLE_SIGNAL'].includes(st.ui_state) && inBattle();
  rail.classList.toggle('dim', Boolean(videoLost));
  if (videoLost) {
    el.className = 'banner banner-red';
    el.textContent = `Video lost · last board ${Math.round((Date.now() - S.lastBoardAt) / 1000)} s ago`;
    el.hidden = false;
    return;
  }
  const relevant = inBattle() || isPreview();
  if (relevant && st && st.ui_state !== 'STARTING' && !helperOk() && (S.helper || (st.damage && st.damage.available === false))) {
    el.className = 'banner banner-amber';
    el.textContent = 'Damage and sets are offline. Bot play still works.';
    el.hidden = false;
    return;
  }
  el.hidden = true;
}

// ---------- speed line ----------
// The helper's caption is written for its desktop app; say the same thing in player terms.
function speedLegend(sl) {
  const marks = sl.marks || [];
  const parts = [];
  if (marks.some((m) => m.interval)) parts.push('bars = possible speed range');
  if (marks.some((m) => m.assumed)) parts.push('* = assumed set');
  return parts.length ? `<div class="cap muted" style="font-size:12px">${parts.join(' · ')}</div>` : '';
}

function renderSpeed() {
  const el = $('speed');
  const h = helperView();
  const sl = h && h.mode === 'battle' ? h.speed_line : null;
  if (!sl || !(sl.marks || []).length) {
    const fallback = (S.state && S.state.damage && S.state.damage.speed) || [];
    if (inBattle() && fallback.length) {
      const tr = S.state.damage.trick_room;
      setHTML(el, `<div class="sp-head"><h2>Speed order</h2>${tr ? '<span class="tr-banner">TRICK ROOM · slower moves first</span>' : '<span class="cap">first → last</span>'}</div>
        <div class="row">${fallback.map((r) => `<span class="pill ${r.side === 'us' ? '' : 'pill-likely'}">${esc(r.species)} ${r.exact ? r.max_spe : `${r.min_spe ?? '?'}–${r.max_spe ?? '?'}`}</span>`).join('<span class="muted">›</span>')}</div>`);
    } else {
      setHTML(el, `<div class="sp-head"><h2>Speed</h2></div><div class="empty">Speed order appears when both sides are on the field.</div>`);
    }
    return;
  }
  setHTML(el, `<div class="sp-head"><h2>Speed</h2>${sl.trick_room ? '<span class="tr-banner">TRICK ROOM · slower moves first</span>' : '<span class="cap">faster →</span>'}</div>${speedSvg(sl, el.clientWidth - 24)}${speedLegend(sl)}`);
}

function speedSvg(sl, width) {
  const W = Math.max(240, width || 400);
  const marks = (sl.marks || []).filter((m) => !m.unknown);
  const unknown = (sl.marks || []).filter((m) => m.unknown);
  const lanesUs = Math.max(1, ...marks.filter((m) => m.side === 'us').map((m) => (m.lane || 0) + 1));
  const lanesThem = Math.max(1, ...marks.filter((m) => m.side !== 'us').map((m) => (m.lane || 0) + 1));
  const L = 26; const IC = 24; const pad = 14;
  const axisY = pad + lanesUs * L + 4;
  const H = axisY + lanesThem * L + 18;
  const x = (f) => pad + Math.max(0, Math.min(1, f)) * (W - 2 * pad);
  let g = `<line x1="${pad}" y1="${axisY}" x2="${W - pad}" y2="${axisY}" stroke="#3a4a63" stroke-width="2"/>`;
  (sl.ticks || []).forEach((t) => {
    g += `<line x1="${x(t.frac)}" y1="${axisY - 3}" x2="${x(t.frac)}" y2="${axisY + 3}" stroke="#3a4a63"/>`;
    g += `<text x="${x(t.frac)}" y="${H - 3}" fill="#7d8ba0" font-size="10" text-anchor="middle">${esc(Math.round(t.value))}</text>`;
  });
  marks.forEach((m) => {
    const us = m.side === 'us';
    const color = us ? 'var(--ours)' : 'var(--theirs)';
    const lane = m.lane || 0;
    const cy = us ? axisY - 4 - (lane + 0.5) * L : axisY + 4 + (lane + 0.5) * L;
    if (m.interval && m.frac_low !== null && m.frac_high !== null) {
      g += `<line x1="${x(m.frac_low)}" y1="${cy}" x2="${x(m.frac_high)}" y2="${cy}" stroke="${color}" stroke-width="3" stroke-dasharray="${us ? '' : '4 3'}" opacity=".7"/>`;
    }
    g += `<line x1="${x(m.frac)}" y1="${cy}" x2="${x(m.frac)}" y2="${axisY}" stroke="${color}" stroke-width="1" opacity=".5"/>`;
    g += `<g class="spm" data-inspect="${esc(m.key ? `battler:${m.key}` : '')}" style="cursor:${m.key ? 'pointer' : 'default'}">`;
    g += `<circle cx="${x(m.frac)}" cy="${cy}" r="${IC / 2 + 1}" fill="${us ? '#13233a' : '#0b0f14'}" stroke="${color}" stroke-width="2" stroke-dasharray="${us ? '' : '3 2'}"/>`;
    g += `<image href="${iconUrl(m.icon)}" x="${x(m.frac) - IC / 2}" y="${cy - IC / 2}" width="${IC}" height="${IC}"/>`;
    if (m.assumed) g += `<text x="${x(m.frac) + IC / 2 + 1}" y="${cy - IC / 2 + 8}" fill="${color}" font-size="13" font-weight="700">*</text>`;
    g += `<title>${esc(m.form_label || m.species)}: ${esc(m.value_text)}${(m.modifiers || []).length ? ` (${esc(m.modifiers.join(', '))})` : ''}</title></g>`;
  });
  const unk = unknown.length ? `<div class="muted" style="font-size:12px">Speed unknown: ${unknown.map((m) => esc(m.form_label || m.species)).join(', ')}</div>` : '';
  return `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Speed order">${g}</svg>${unk}`;
}

// ---------- tabs ----------
function currentTab() {
  const st = S.state || {};
  if (isPreview()) return 'sets';
  if (st.choice_reason === 'FORCE_SWITCH' && ['PARTY_SCREEN', 'FORCE_SWITCH'].includes(st.physical_screen)) return 'threats';
  return S.userTab;
}

function renderTabs() {
  const tab = currentTab();
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('on', t.dataset.tab === tab));
  const body = $('tabBody');
  const h = helperView();
  let html = '';
  if (damageFailed() && tab !== 'sets') {
    html = '<div class="muted">The damage calculator failed on this board. Bot play still works; use Fix if a Pokémon was misread.</div>';
  } else if (!h || h.mode === 'none') {
    html = `<div class="muted">${inBattle() ? 'Damage and threats appear once both sides are on the field.' : 'Matched teams, damage and threats appear at team preview and in battle.'}</div>`;
    if (tab === 'damage' && S.state && S.state.damage && (S.state.damage.outgoing || []).length) html = damageFallback(S.state.damage);
  } else if (tab === 'damage') html = h.mode === 'battle' ? damageTab(h) : '<div class="muted">Damage appears once the battle starts.</div>';
  else if (tab === 'threats') html = h.mode === 'battle' ? threatsTab(h) : '<div class="muted">Threats appear once the battle starts.</div>';
  else html = setsTab(h);
  setHTML(body, html);
}

function topPlayTargets() {
  const rec = S.state && S.state.advice_status === 'ready' ? S.state.recommendation : null;
  if (!rec || !rec.candidates || !rec.candidates[0]) return new Set();
  const p = parseCandidate(rec.candidates[0], rec.phase);
  const out = new Set();
  if (!p.team) p.slots.forEach((s) => s.actor && out.add(`${toId(s.actor)}|${toId(s.move)}|${toId(s.target)}`));
  return out;
}

function damageTab(h) {
  const groups = h.damage || [];
  if (!groups.length) return '<div class="muted">No damage to show for this board.</div>';
  const tops = topPlayTargets();
  const targets = ['opp_a', 'opp_b'].map((k) => h.battlers[k]).filter(Boolean);
  return groups.map((g) => {
    const rows = (g.rows || []).filter((r) => !(r.cells || []).every((c) => c.status_move));
    if (!rows.length) return '';
    return `<div class="tsec">${esc(g.attacker)}</div>${rows.map((r) => {
      const cells = targets.map((t) => {
        const c = (r.cells || []).find((x) => x.target_key === t.key) || (r.cells || []).find((x) => toId(x.target) === toId(t.species));
        if (!c) return '<div class="cell muted">—</div>';
        const isTop = tops.has(`${toId(g.attacker)}|${toId(r.move)}|${toId(c.target)}`) || (r.is_spread && [...tops].some((k) => k.startsWith(`${toId(g.attacker)}|${toId(r.move)}|`)));
        return damageCell(c, isTop, 'us');
      }).join('');
      return `<div class="drow${targets.length === 1 ? ' one' : ''}"><div class="mv">${esc(r.move)}<small>${esc(r.move_type)}${r.is_spread ? ` · ${esc(r.spread_label || 'spread')}` : ''}</small></div>${cells}</div>`;
    }).join('')}`;
  }).join('') + `<div class="muted" style="font-size:12px;margin-top:6px">Columns: ${targets.map((t) => (isSingles() ? esc(t.species) : `their ${t.key === 'opp_b' ? 'right' : 'left'} (${esc(t.species)})`)).join(', ')}</div>`;
}

function damageCell(c, isTop, side) {
  if (c.immune) return `<div class="cell"><div class="v muted">Immune</div></div>`;
  if (c.min_pct === null || c.min_pct === undefined) return `<div class="cell"><div class="v muted">${esc(c.text || '—')}</div></div>`;
  const lo = Math.min(100, c.min_pct); const hi = Math.min(100, c.max_pct);
  return `<div class="cell${isTop ? ' top' : ''}"><div class="rng ${side === 'us' ? '' : 'them'}"><i style="left:${lo}%;width:${Math.max(1.5, hi - lo)}%"></i></div>
    <div class="v"><span class="pct">${range(c.min_pct, c.max_pct)}</span> ${koPill(c.ko_text)}</div></div>`;
}

function damageFallback(d) {
  return `<div class="tsec">Your damage</div>${(d.outgoing || []).filter((r) => !r.status_move).map((r) => `<div class="trow"><span>${esc(r.attacker)} ${esc(r.move)} → ${esc(r.target)}</span><span><span class="pct">${range(r.min_pct, r.max_pct)}</span> ${koPill(r.ko)}</span></div>`).join('')}`;
}

function threatsTab(h) {
  const forced = (S.state || {}).choice_reason === 'FORCE_SWITCH';
  const groups = h.threats || [];
  if (!groups.length) return '<div class="muted">No threats computed for this board.</div>';
  return (forced ? '<div class="tsec">Threats to your remaining Pokémon</div>' : '') + groups.map((g) => `
    <div class="tsec">Threats to ${esc(g.defender)}</div>
    ${g.survival_text ? `<div style="margin-bottom:4px">${esc(g.survival_text)}</div>` : ''}
    ${(g.revealed || []).map((t) => threatRow(t, 'Seen')).join('')}
    ${(g.possible || []).map((t) => threatRow(t, t.source_label || 'Possible')).join('')}
    ${!(g.revealed || []).length && !(g.possible || []).length ? '<div class="muted">No damaging attacks known.</div>' : ''}`).join('');
}

// Threats hit your Pokémon, whose HP the game shows as numbers: give the HP damage next to the percent.
function hpDamage(x) {
  if (x.hp_low === null || x.hp_low === undefined || x.hp_high === null || x.hp_high === undefined) return '';
  const span = x.hp_low === x.hp_high ? `${x.hp_low}` : `${x.hp_low}–${x.hp_high}`;
  return `<span class="hpd" title="HP damage out of ${esc(x.hp_max ?? '?')} max HP">${esc(span)} HP</span>`;
}

function threatRow(t, src) {
  return `<div class="trow"><span>${esc(t.attacker)} ${esc(t.move)} <span class="src">${esc(src)}</span></span><span class="pct">${hpDamage(t)} ${esc(t.damage_text || '')}</span></div>`;
}

function setsTab(h) {
  const s = h.sets || {};
  const hyps = s.hypotheses || [];
  const bundles = s.bundles || [];
  const battle = h.mode === 'battle';
  let html = battle ? `<div class="tsec">How sets are guessed</div><div><b>${esc(s.mode_label || 'Seen only')}</b>${s.mode_blurb ? ` · <span class="muted">${esc(s.mode_blurb)}</span>` : ''}</div>` : '';
  const MATCH = { exact_roster: 'same six', partial_roster: 'partly matches', same_roster_other_spread: 'same six, other spreads', species_overlap: 'shares species', unlisted: 'not a published team' };
  const published = hyps.filter((x) => x.match_category !== 'unlisted');
  html += `<div class="tsec">Matched public teams</div>`;
  html += published.length ? published.slice(0, 6).map((x) => `<div class="hyp"><b>${esc(x.roster_name)}</b> <span class="muted">${esc(MATCH[x.match_category] || x.match_category)}</span>
      <div class="r">${esc((x.match_reasons || []).join(' · '))}${(x.contradictions || []).length ? ` · contradicts: ${esc(x.contradictions.join(', '))}` : ''}</div>
      ${x.members_summary ? `<div class="r">${esc(x.members_summary)}</div>` : ''}</div>`).join('') : '<div class="muted">No public team matches this roster.</div>';
  if (!battle) return html;
  html += `<div class="tsec">Candidate sets used for damage</div>`;
  html += bundles.length ? bundles.slice(0, 5).map((b) => `<div class="bundle${b.selected ? ' sel' : ''}">
      <b>${esc(b.label)}</b> ${b.weight_text ? `<span class="muted">${esc(b.weight_text)}</span>` : ''}${b.selected ? ' <span class="pill pill-quiet">in use</span>' : ''}
      ${(b.members || []).map((m) => `<div class="m">${esc(m.species)}: ${esc([m.item, m.ability, m.spread_text].filter(Boolean).join(' · '))}${(m.missing || []).length ? ` <span class="muted">(unknown: ${esc(m.missing.join(', '))})</span>` : ''}</div>`).join('')}
      ${b.source_name ? `<div class="m"${b.source_url ? ` title="${esc(b.source_url)}"` : ''}>Source: ${esc(b.source_name)}</div>` : ''}</div>`).join('') : '<div class="muted">Only what has been seen in battle is used.</div>';
  if (s.source_attribution) html += `<div class="muted" style="font-size:12px;margin-top:8px">${esc(s.source_attribution)}</div>`;
  return html;
}

// ---------- dock ----------
function renderDock() {
  const dock = $('dock');
  const m = mem();
  const h = helperView();
  if (isPreview()) {
    dock.className = 'dock scout';
    const scouts = (h && h.scouting && h.scouting.length) ? h.scouting : (m.enemy_team || []).map((e) => ({ species: e.species, icon: e.species_id, types: [], items: [], abilities: [], moves: [], matched_team_count: 0, unknown: !e.species_id || e.species_id === 'unknown' }));
    const src = h && h.usage_source ? h.usage_source : null;
    const head = `<div class="dock-head">Their team${src && src.kind !== 'none' ? ` · usage from ${esc(src.label)}${src.date ? ` (${esc(shortDate(src.date))})` : ''}` : ''}</div>`;
    setHTML(dock, head + scouts.map((sc, i) => scoutCard(sc, i)).join(''));
    return;
  }
  dock.className = 'dock';
  if (!inBattle()) {
    const tags = isSingles() ? ['THEIRS', 'YOURS'] : ['THEIR LEFT', 'THEIR RIGHT', 'YOUR LEFT', 'YOUR RIGHT'];
    dock.classList.toggle('singles', isSingles());
    setHTML(dock, tags.map((t) => `<div class="bcard empty"><span class="tag">${t}</span><span>—</span></div>`).join(''));
    return;
  }
  dock.classList.toggle('singles', isSingles());
  setHTML(dock, (isSingles() ? [oppCard(1), ownCard(0)] : [oppCard(0), oppCard(1), ownCard(0), ownCard(1)]).join(''));
}

// The advisor's own calc for this board failed: helper damage from an earlier board must not show.
function damageFailed() {
  const d = S.state && S.state.damage;
  return Boolean(d && d.available === false);
}

function helperBattler(key, speciesId) {
  if (damageFailed()) return null;
  const hv = helperView();
  const b = hv && hv.mode === 'battle' && hv.battlers ? hv.battlers[key] : null;
  if (!b) return null;
  const id = String(b.entity_id || '').split(':').pop();
  return !speciesId || id === speciesId || toId(b.species) === speciesId ? b : null;
}

function boostsHtml(boosts) {
  return Object.entries(boosts || {}).filter(([, v]) => v).map(([k, v]) => `<span class="pill">${v > 0 ? '+' : ''}${esc(v)} ${esc(STAT[k] || k)}</span>`).join('');
}

function factHtml(label, f, fallback) {
  if (f && f.name && (f.state === 'seen' || f.state === 'team')) return `<span class="k">${label}</span> <b>${esc(f.name)}</b>${f.state === 'seen' ? ' <span class="pill pill-seen">seen</span>' : ''}`;
  if (f && f.name && f.state === 'inferred') return `<span class="k">${label}</span> <b>${esc(f.name)}</b> <span class="pill pill-inferred" title="${esc(f.source || '')}">inferred</span>`;
  if (f && f.name && f.state === 'likely') return `<span class="k">${label}</span> <span class="fact-likely">${esc(f.name)}${f.pct !== null && f.pct !== undefined ? ` <span class="src">${Math.round(f.pct)}%</span>` : ` <span class="src">likely</span>`}</span>`;
  if (fallback) return `<span class="k">${label}</span> <b>${esc(fallback)}</b> <span class="pill pill-seen">seen</span>`;
  return `<span class="k">${label}</span> <span class="muted">—</span>`;
}

function hitLine(label, hit, { hp = false } = {}) {
  if (!hit) return `<div class="line"><span class="k">${label}:</span> <span class="muted">${helperOk() ? '—' : 'Calc offline'}</span></div>`;
  return `<div class="line" title="${esc(`${hit.attacker} ${hit.move} → ${hit.target}`)}"><span class="k">${label}:</span> ${esc(hit.attacker)} <b>${esc(hit.move)}</b> ${hp ? hpDamage(hit) : ''} <span class="pct">${range(hit.min_pct, hit.max_pct)}</span> ${koPill(hit.ko_text)}</div>`;
}

function oppCard(i) {
  const m = mem();
  const slot = (m.opp_slots || [])[i] || {};
  const tag = isSingles() ? 'THEIRS' : `THEIR ${SLOT[i].toUpperCase()}`;
  const fixed = (m.manual_overrides || {})[`opp_slot_${i}`] !== undefined;
  if (!slot.species_id || slot.status === 'CONFIRMED_VACANT') {
    return `<div class="bcard them empty${fixed ? ' fixed-mark' : ''}"><span class="tag">${tag}</span><span>${slot.status === 'CONFIRMED_VACANT' ? 'Empty' : 'Not seen yet'}</span><button class="card-btn" data-fixgo="opp:${i}" title="Fix">${icon('pencil')}</button></div>`;
  }
  const live = (m.opp_actives || []).find((o) => o.species_id === slot.species_id) || {};
  const b = helperBattler(`opp_${i ? 'b' : 'a'}`, slot.species_id);
  const hpPct = slot.hp_pct ?? live.hp_pct;
  const seenMoves = live.moves || [];
  let moves;
  if (seenMoves.length) moves = `<span class="k">Seen</span> ${seenMoves.slice(0, 4).map((mv) => `<span class="pill pill-seen">${esc(mv)}</span>`).join('')}${seenMoves.length > 4 ? `<span class="muted">+${seenMoves.length - 4}</span>` : ''}`;
  else if (b && (b.moves || []).length) moves = `<span class="k">Likely</span> <span class="fact-likely">${b.moves.filter((x) => !x.seen).slice(0, 3).map((x) => `${esc(x.name)}${x.pct !== null && x.pct !== undefined ? ` <span class="src">${Math.round(x.pct)}%</span>` : ''}`).join(' · ')}</span>`;
  else moves = '<span class="k">Moves</span> <span class="muted">none seen</span>';
  return `<div class="bcard them${fixed ? ' fixed-mark' : ''}" data-inspect="battler:opp_${i ? 'b' : 'a'}">
    <div class="hd"><img src="${iconUrl(b ? b.icon : slot.species_id)}" alt=""><div class="grow"><div class="tag">${tag}${slot.status === 'HIDDEN_COMMANDER' ? ' · COMMANDER' : ''}</div><div class="nm">${esc(b ? b.form_label || b.species : slot.species)}</div></div>
      <button class="card-btn" data-fixgo="opp:${i}" title="Fix this Pokémon">${icon('pencil')}</button></div>
    <div class="hp"><div class="hpbar ${hpPct < 25 ? 'low' : hpPct < 50 ? 'mid' : ''}"><i style="width:${Math.max(0, Math.min(100, hpPct ?? 100))}%"></i></div><span class="pct">${pct(hpPct)}</span></div>
    <div class="row">${live.status ? `<span class="pill pill-amber">${esc(STATUS[live.status] || live.status)}</span>` : ''}${live.perish_count ? `<span class="pill pill-red" title="Faints when the count reaches 0; switching out resets it">Perish ${live.perish_count}</span>` : ''}${boostsHtml(live.boosts)}</div>
    <div class="row opt-wide">${factHtml('Item', b && b.item, live.item)}</div>
    <div class="row opt-wide">${factHtml('Ability', b && b.ability, live.ability)}</div>
    <div class="row">${moves}</div>
    ${hitLine('Your best', b && b.best_hit)}
  </div>`;
}

function ownCard(i) {
  const m = mem();
  const slot = (m.own_slots || [])[i] || {};
  const tag = isSingles() ? 'YOURS' : `YOUR ${SLOT[i].toUpperCase()}`;
  const fixed = (m.manual_overrides || {})[`own_slot_${i}`] !== undefined;
  const st = S.state || {};
  const forced = st.choice_reason === 'FORCE_SWITCH';
  if (!slot.species_id || slot.status === 'CONFIRMED_VACANT') {
    const bench = (m.own_bench || []);
    const benchHtml = forced && bench.length ? `<div class="bench">${bench.map((x) => `<span class="b${x.fainted ? ' fainted' : ''}"><img src="${iconUrl(x.species_id)}" alt="">${esc(x.species)} ${x.fainted ? '' : `<span class="num">${x.hp}/${x.max_hp}</span>`}</span>`).join('')}</div>` : '';
    return `<div class="bcard us${forced ? '' : ' empty'}${fixed ? ' fixed-mark' : ''}"><div class="hd"><div class="grow"><div class="tag">${tag}</div><div class="nm">${forced ? 'Replacement needed' : (slot.status === 'CONFIRMED_VACANT' ? 'Empty' : 'Not seen yet')}</div></div>
      <button class="card-btn" data-fixgo="own:${i}" title="Fix">${icon('pencil')}</button></div>${benchHtml}</div>`;
  }
  const live = (m.own_actives || []).find((o) => o.species_id === slot.species_id) || {};
  const b = helperBattler(`own_${i ? 'b' : 'a'}`, slot.species_id);
  const hp = slot.hp ?? live.hp; const max = slot.max_hp ?? live.max_hp;
  const frac = max ? (100 * hp) / max : 100;
  const pills = [];
  if (slot.hp_carried) pills.push('<span class="pill pill-amber">HP unconfirmed</span>');
  if (live.mega) pills.push('<span class="pill pill-mega">MEGA</span>');
  if (live.status) pills.push(`<span class="pill pill-amber">${esc(STATUS[live.status] || live.status)}</span>`);
  if (live.trapped) pills.push(`<span class="pill pill-red">Trapped${live.trapped.move ? ` by ${esc(live.trapped.move)}` : ''}</span>`);
  if (live.choice_locked_move) pills.push(`<span class="pill">Locked: ${esc(live.choice_locked_move)}</span>`);
  if (live.protect_streak) pills.push(`<span class="pill pill-amber">Protect ×${live.protect_streak}</span>`);
  if (live.perish_count) pills.push(`<span class="pill pill-red" title="Faints when the count reaches 0; switching out resets it">Perish ${live.perish_count}</span>`);
  const threat = b && b.biggest_threat;
  return `<div class="bcard us${fixed ? ' fixed-mark' : ''}" data-inspect="battler:own_${i ? 'b' : 'a'}">
    <div class="hd"><img src="${iconUrl(b ? b.icon : slot.species_id)}" alt=""><div class="grow"><div class="tag">${tag}</div><div class="nm">${esc(b ? b.form_label || b.species : slot.species)}</div></div>
      <button class="card-btn" data-fixgo="own:${i}" title="Fix this Pokémon">${icon('pencil')}</button></div>
    <div class="hp"><div class="hpbar ${frac < 25 ? 'low' : frac < 50 ? 'mid' : ''}"><i style="width:${Math.max(0, Math.min(100, frac))}%"></i></div><span class="pct">${hp ?? '—'}/${max ?? '—'}</span></div>
    <div class="row">${pills.join('')}${boostsHtml(live.boosts)}</div>
    <div class="row opt-wide">${factHtml('Item', b && b.item, live.item)}</div>
    ${hitLine('Biggest threat', threat, { hp: true })}
    ${b && b.survival_text ? `<div class="line muted opt-wide" title="${esc(b.survival_text)}">${esc(b.survival_text)}</div>` : ''}
  </div>`;
}

function scoutCard(sc, i) {
  const m = mem();
  const e = (m.enemy_team || [])[i] || {};
  if (sc.unknown || !sc.species || String(sc.species).toLowerCase() === 'unknown' || e.species_id === 'unknown') {
    return `<div class="bcard them empty"><span class="tag">SLOT ${i + 1}</span><span>Not read yet</span><button class="card-btn" data-fixgo="preview:${i}" title="Fix">${icon('pencil')}</button></div>`;
  }
  const items = (sc.items || []).slice(0, 2).map((x) => `${esc(x.name)} <span class="src">${Math.round(x.pct)}%</span>`).join(' · ');
  const abil = (sc.abilities || []).slice(0, 1).map((x) => `${esc(x.name)} <span class="src">${Math.round(x.pct)}%</span>`).join('');
  const moves = (sc.moves || []).slice(0, 4).map((x) => `${esc(x.name)} <span class="src">${Math.round(x.pct)}%</span>`).join(' · ');
  const noData = !items && !abil && !moves;
  return `<div class="bcard them${e.fainted ? ' fainted' : ''}" data-inspect="scout:${i}">
    <div class="hd"><img src="${iconUrl(sc.icon || e.species_id)}" alt=""><div class="grow"><div class="tag">${esc((sc.types || []).join(' / ') || `SLOT ${i + 1}`)}</div><div class="nm">${esc(sc.species)}</div></div>
      <button class="card-btn" data-fixgo="preview:${i}" title="Fix this slot">${icon('pencil')}</button></div>
    ${sc.speed_range ? `<div class="line"><span class="k">Speed</span> <span class="num">${sc.speed_range.low}–${sc.speed_range.high}</span>${sc.base_stats && sc.base_stats.spe ? ` <span class="muted">(base ${sc.base_stats.spe})</span>` : ''}</div>` : ''}
    ${noData ? '<div class="line muted">No usage data</div>' : `
      ${items ? `<div class="line fact-likely"><span class="k">Usually</span> ${items}</div>` : ''}
      ${abil ? `<div class="line fact-likely opt-wide"><span class="k">Ability</span> ${abil}</div>` : ''}
      ${moves ? `<div class="line fact-likely" title="${esc((sc.moves || []).map((x) => x.name).join(', '))}"><span class="k">Moves</span> ${moves}</div>` : ''}`}
    ${sc.matched_team_count ? `<div class="line opt-wide"><span class="k">On</span> ${sc.matched_team_count} matched public team${sc.matched_team_count === 1 ? '' : 's'}</div>` : ''}
  </div>`;
}

// ---------- inspect (reference card in the rail) ----------
function renderInspect() {
  const el = $('inspect');
  const st = S.state || {};
  if (S.inspect && !S.inspectPinned && S.inspectRev !== null && st.decision_rev !== S.inspectRev) S.inspect = null;
  if (!S.inspect) { el.hidden = true; el.innerHTML = ''; return; }
  const [kind, id] = S.inspect.split(':');
  const h = helperView() || {};
  let html = '';
  if (kind === 'battler') {
    const b = h.battlers && h.battlers[id];
    if (!b) { el.hidden = true; return; }
    html = refCard(b.form_label || b.species, b.icon, b.types, b.reference, [
      b.item && b.item.name ? `Item: ${b.item.name}${b.item.state === 'likely' && b.item.pct != null ? ` (${Math.round(b.item.pct)}%)` : ''}` : '',
      b.ability && b.ability.name ? `Ability: ${b.ability.name}${b.ability.state === 'likely' && b.ability.pct != null ? ` (${Math.round(b.ability.pct)}%)` : ''}` : '',
      (b.moves || []).length ? `Moves: ${b.moves.map((x) => `${x.name}${x.seen ? ' (seen)' : x.pct != null ? ` ${Math.round(x.pct)}%` : ''}`).join(', ')}` : '',
      b.speed && b.speed.text ? `Speed: ${b.speed.text}${(b.speed.modifiers || []).length ? ` (${b.speed.modifiers.join(', ')})` : ''}` : '',
    ]);
  } else if (kind === 'scout') {
    const sc = (h.scouting || [])[Number(id)];
    const e = (mem().enemy_team || [])[Number(id)] || {};
    if (!sc && !e.species_id) { el.hidden = true; return; }
    const s = sc || { species: e.species, icon: e.species_id, types: [] };
    html = refCard(s.species, s.icon, s.types, { base_stats: s.base_stats }, [
      (s.items || []).length ? `Items: ${s.items.map((x) => `${x.name} ${Math.round(x.pct)}%`).join(', ')}` : '',
      (s.abilities || []).length ? `Abilities: ${s.abilities.map((x) => `${x.name} ${Math.round(x.pct)}%`).join(', ')}` : '',
      (s.moves || []).length ? `Moves: ${s.moves.map((x) => `${x.name} ${Math.round(x.pct)}%`).join(', ')}` : '',
      e.moves && e.moves.length ? `Seen this battle: ${e.moves.join(', ')}` : '',
      s.spread_text ? `Common spread: ${s.spread_text}` : '',
      s.speed_range ? `Speed at Lv 50: ${s.speed_range.low}–${s.speed_range.high}` : '',
    ]);
  }
  el.hidden = false;
  setHTML(el, html);
}

function refCard(name, ico, types, ref, lines) {
  const r = ref || {};
  const bs = r.base_stats || {};
  const stats = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'].map((k) => `<div>${k.toUpperCase()}<b class="num">${bs[k] ?? '—'}</b></div>`).join('');
  return `<div class="ihd"><img src="${iconUrl(ico)}" alt=""><div class="grow"><div class="nm">${esc(name)}</div><div class="muted">${esc((types || []).join(' / '))}</div></div>
      <button class="btn btn-sm${S.inspectPinned ? ' on' : ''}" data-act="pin" title="Keep open across turns">${icon('pin')}</button>
      <button class="btn btn-sm" data-act="iclose" title="Close (Esc)">${icon('close')}</button></div>
    ${r.ability_name && r.ability_name !== 'Unknown' ? `<div style="margin-top:6px"><b>${esc(r.ability_name)}</b>${r.ability_effect ? ` <span class="muted">· ${esc(r.ability_effect)}</span>` : ''}</div>` : ''}
    ${(r.possible_abilities || []).length ? `<div class="eff">Possible abilities: ${esc(r.possible_abilities.join(', '))}</div>` : ''}
    <div class="stats">${stats}</div>
    ${r.assumed_mega_label ? `<div class="eff">${esc(r.assumed_mega_label)}</div>` : ''}
    ${lines.filter(Boolean).map((l) => `<div class="eff">${esc(l)}</div>`).join('')}
    ${r.effective_speed_text ? `<div class="eff">Effective speed: ${esc(r.effective_speed_text)}${(r.effective_speed_modifiers || []).length ? ` (${esc(r.effective_speed_modifiers.join(', '))})` : ''}</div>` : ''}`;
}

// ---------- diagnostics ----------
function renderDiag() {
  const d = $('diag');
  if (!d.open) return;
  const st = S.state || {};
  const v = video.stats;
  const sp = st.switch_play || {};
  const rows = [
    ['Format', isSingles() ? 'Singles' : 'Doubles'], ['Screen', st.physical_screen], ['Choice', st.choice_reason], ['Advice', `${st.advice_status || ''} rev ${st.decision_rev ?? ''}`],
    ['Pending', st.pending_reason || '—'], ['CV', `${Math.round(st.cv_ms || 0)} ms · ${st.frames_processed || 0} frames`],
    ['Video', `${v.source} ${v.source === 'camera' ? `${v.fps} fps` : ''} (${v.mode || '—'})${v.error ? ` · ${v.error}` : ''}`],
    ['Window sound', `${audio.stats.state}${audio.stats.label ? ` · ${audio.stats.label}` : ''}${audio.stats.error ? ` · ${audio.stats.error}` : ''}`],
    ['Helper', `${(S.helper && S.helper.mode) || '—'} · ${(S.helperFp || '').slice(0, 10)}`],
    ['Model', st.model_label], ['Log', st.log_dir_short],
  ];
  setHTML($('diagBody'), rows.map(([k, val]) => `<dt>${esc(k)}</dt><dd title="${esc(val ?? '')}">${esc(val ?? '—')}</dd>`).join(''));
}

// ---------------------------------------------------------------- misc
function shortDate(d) {
  const t = Date.parse(d);
  return Number.isNaN(t) ? String(d) : new Date(t).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

function setHTML(el, html) {
  if (el._last === html) return;
  el._last = html;
  el.innerHTML = html;
}

let toastTimer = null;
function toast(msg, err = false) {
  const el = $('toast');
  el.className = `toast${err ? ' err' : ''}`;
  el.innerHTML = `${err ? '<button aria-label="Dismiss">✕</button>' : ''}${esc(msg)}`;
  el.hidden = false;
  clearTimeout(toastTimer);
  if (err) el.querySelector('button').onclick = () => { el.hidden = true; };
  else toastTimer = setTimeout(() => { el.hidden = true; }, 3000);
}

function openFix(target) {
  const [kind, idx] = String(target).split(':');
  fixes.open(kind, idx === undefined ? null : Number(idx));
}

// ---------------------------------------------------------------- events
document.addEventListener('click', (ev) => {
  const t = ev.target.closest('[data-fixgo],[data-fix],[data-inspect],[data-alt],[data-act],.tab,#fixesChip,#btnFix,#btnTheater,#btnSound');
  if (!t) return;
  if (t.dataset.fixgo) { ev.stopPropagation(); openFix(t.dataset.fixgo); return; }
  if (t.dataset.fix === 'field') { fixes.open('field'); return; }
  if (t.id === 'btnFix') { fixes.isOpen() && fixes.kind === 'all' ? fixes.close() : fixes.open('all'); return; }
  if (t.id === 'btnTheater') { toggleTheater(); return; }
  if (t.id === 'btnSound') { audio.toggle(); renderSound(); return; }
  if (t.id === 'fixesChip') {
    if (t.dataset.armed === '1') {
      t.dataset.armed = '';
      fixes.send({ action: 'clear_override', key: 'all' }, 'All fixes cleared.');
    } else {
      t.dataset.armed = '1';
      t.textContent = 'Clear all fixes? Click again';
      setTimeout(() => { t.dataset.armed = ''; renderTop(); }, 3000);
    }
    return;
  }
  if (t.classList.contains('tab')) { S.userTab = t.dataset.tab; renderTabs(); return; }
  if (t.dataset.alt) {
    const n = Number(t.dataset.alt);
    if (!Number.isNaN(n)) { S.openAlt = S.openAlt === n ? -1 : n; $('bot')._last = null; renderBot(); }
    return;
  }
  if (t.dataset.act === 'pin') { S.inspectPinned = !S.inspectPinned; $('inspect')._last = null; renderInspect(); return; }
  if (t.dataset.act === 'iclose') { S.inspect = null; S.inspectPinned = false; renderInspect(); return; }
  if (t.dataset.inspect) {
    S.inspect = S.inspect === t.dataset.inspect ? null : t.dataset.inspect;
    S.inspectRev = (S.state || {}).decision_rev ?? null;
    renderInspect();
  }
});

$('teamSelect').addEventListener('change', (ev) => fixes.send({ action: 'select_team', team_id: ev.target.value }, 'Team switched.'));
$('diag').addEventListener('toggle', renderDiag);

// Speaker button: window sound is optional (OBS's audio monitoring normally plays the game sound).
const SOUND_WHY = {
  no_permission: 'not allowed for this window (restart it with start_switch_play)',
  not_found: 'capture card audio input not found',
  error: 'capture card audio could not be opened',
  replay: 'replays have no sound here',
  off: 'starting',
};
function renderSound() {
  const btn = $('btnSound');
  const a = audio.stats;
  const playing = a.state === 'on';
  const html = icon(playing ? 'sound' : 'mute');
  if (btn._html !== html) { btn.innerHTML = html; btn._html = html; }
  btn.classList.toggle('on', playing);
  btn.classList.toggle('off', a.enabled && !playing);
  btn.title = !a.enabled
    ? 'Window sound off: the game sound plays through OBS (audio monitoring). Click or press M to play it in this window instead.'
    : playing
      ? `Window sound on (${a.label}). If you also hear the game from OBS, turn this off (M) to avoid the echo.`
      : `Window sound: ${SOUND_WHY[a.state] || a.state}${a.error ? ` (${a.error})` : ''}. M turns it off.`;
}

function toggleTheater() {
  S.theater = !S.theater;
  document.body.classList.toggle('theater', S.theater);
  $('btnTheater').classList.toggle('on', S.theater);
  try { localStorage.setItem('switchPlay.theater', S.theater ? '1' : ''); } catch (_) { /* private mode */ }
}

document.addEventListener('keydown', (ev) => {
  const typing = ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement && document.activeElement.tagName);
  if (ev.key === 'Escape') {
    if (fixes.isOpen()) fixes.close();
    else if (S.inspect) { S.inspect = null; S.inspectPinned = false; renderInspect(); }
    return;
  }
  if (typing) return;
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'e') { ev.preventDefault(); fixes.isOpen() ? fixes.close() : fixes.open('all'); return; }
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  if (ev.key === 'f' || ev.key === 'F') toggleTheater();
  else if (ev.key === 'm' || ev.key === 'M') { audio.toggle(); renderSound(); }
  else if (ev.key === '1' || ev.key === '2' || ev.key === '3') { S.userTab = ['damage', 'threats', 'sets'][Number(ev.key) - 1]; renderTabs(); }
  else if (ev.key === '`') { const d = $('diag'); d.open = !d.open; }
});

window.addEventListener('resize', () => { $('speed')._last = null; renderSpeed(); });

try { if (localStorage.getItem('switchPlay.theater') === '1') toggleTheater(); } catch (_) { /* ignore */ }
hydrateIcons();
render();
poll();
