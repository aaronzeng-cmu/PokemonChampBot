// Fix panels: correct a misread without covering the game. Every panel opens over the rail's tabs area
// and sends the same POST /api/override payloads as the Switch advisor HUD.

import { esc, fuzzyScore, icon, iconUrl, toId } from './util.js';

const STATS = [['atk', 'Atk'], ['def', 'Def'], ['spa', 'SpA'], ['spd', 'SpD'], ['spe', 'Spe']];
// An empty box is "no value", not 0 (0 HP would mark the Pokémon fainted).
function readNumber(input) {
  const raw = input ? String(input.value).trim() : '';
  return raw === '' ? NaN : Number(raw);
}

const WEATHERS = [['None', 'None'], ['Snow', 'Snow'], ['SunnyDay', 'Sun'], ['RainDance', 'Rain'], ['Sandstorm', 'Sand']];
const TERRAINS = [['None', 'None'], ['Grassy Terrain', 'Grassy'], ['Psychic Terrain', 'Psychic'], ['Electric Terrain', 'Electric'], ['Misty Terrain', 'Misty']];
const SIDES = ['Tailwind', 'Reflect', 'Light Screen', 'Aurora Veil'];
const SLOT_NAME = ['left', 'right'];
// In Ranked Singles there is one Pokémon per side (yours: own slot 0, theirs: opp slot 1).
function singlesMem(mem) { return (mem && mem.battle_format) === 'singles'; }
function slotName(mem, side, idx) {
  if (singlesMem(mem)) return side === 'opp' ? 'their Pokémon' : 'your Pokémon';
  return `${side === 'opp' ? 'their' : 'your'} ${SLOT_NAME[idx]}`;
}
function capFirst(s) { return s.charAt(0).toUpperCase() + s.slice(1); }

export async function sendOverride(payload) {
  try {
    const res = await fetch('/api/override', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const out = await res.json();
    return out && typeof out === 'object' ? out : { ok: false, error: 'bad response' };
  } catch (err) {
    return { ok: false, error: err.message || String(err) };
  }
}

function picker(container, { placeholder, options, onPick }) {
  container.classList.add('fz');
  container.innerHTML = `<input type="text" placeholder="${esc(placeholder)}" autocomplete="off" spellcheck="false"><div class="menu" role="listbox"></div>`;
  const input = container.querySelector('input');
  const menu = container.querySelector('.menu');
  let matches = [];
  let hi = 0;
  const draw = () => {
    const q = input.value.trim();
    matches = options()
      .map((o) => ({ ...o, sc: Math.max(fuzzyScore(q, o.name), o.id ? fuzzyScore(q, o.id) : 0) + (o.boost || 0) }))
      .filter((o) => o.sc > (o.boost || 0) || (!q && o.sc > 0))
      .sort((a, b) => b.sc - a.sc || a.name.localeCompare(b.name))
      .slice(0, 12);
    hi = 0;
    menu.innerHTML = matches.length
      ? matches.map((m, i) => `<div class="opt${i === 0 ? ' hi' : ''}" data-i="${i}" role="option"><span>${esc(m.name)}</span><small>${esc(m.tag || '')}</small></div>`).join('')
      : '<div class="opt"><small>No matches</small></div>';
    menu.classList.add('open');
    menu.querySelectorAll('.opt[data-i]').forEach((el) => el.addEventListener('mousedown', (ev) => {
      ev.preventDefault();
      pick(matches[Number(el.dataset.i)]);
    }));
  };
  const pick = (m) => {
    if (!m) return;
    input.value = m.name;
    menu.classList.remove('open');
    input.blur();
    onPick(m);
  };
  input.addEventListener('focus', () => { input.select(); draw(); });
  input.addEventListener('input', draw);
  input.addEventListener('blur', () => setTimeout(() => menu.classList.remove('open'), 120));
  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
      ev.preventDefault();
      if (!matches.length) return;
      hi = (hi + (ev.key === 'ArrowDown' ? 1 : matches.length - 1)) % matches.length;
      menu.querySelectorAll('.opt').forEach((el, i) => el.classList.toggle('hi', i === hi));
    } else if (ev.key === 'Enter') {
      ev.preventDefault();
      pick(matches[hi]);
    } else if (ev.key === 'Escape') {
      menu.classList.remove('open');
      input.blur();
      ev.stopPropagation();
    }
  });
  return input;
}

export class FixPanels {
  constructor({ el, app }) {
    this.el = el;
    this.app = app;          // { state(), catalog(), helper(), applyState(s), toast(msg, err) }
    this.kind = null;
    this.arg = null;
  }

  isOpen() { return !this.el.hidden; }

  close() {
    this.el.hidden = true;
    this.el.innerHTML = '';
    this.kind = null;
  }

  open(kind, arg = null) {
    this.kind = kind;
    this.arg = arg;
    this.el.hidden = false;
    this.render();
  }

  /** Re-render on state changes unless the user is typing in this panel. */
  refresh() {
    if (!this.isOpen()) return;
    if (this.el.contains(document.activeElement) && ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
    this.render();
  }

  async send(payload, okText) {
    const out = await sendOverride(payload);
    if (!out.ok) {
      this.app.toast(`Couldn't apply the fix: ${out.error || 'unknown error'}`, true);
      return false;
    }
    if (out.state) this.app.applyState(out.state);
    this.app.toast(okText ? `${okText} Bot play updated.` : 'Updated. Bot play recomputed.');
    this.render();
    return true;
  }

  // ---------- helpers ----------
  mem() { return (this.app.state() || {}).memory || {}; }
  overrides() { return this.mem().manual_overrides || {}; }

  speciesOptions() {
    const roster = new Set((this.mem().enemy_team || []).map((e) => e.species_id).filter((x) => x && x !== 'unknown'));
    return (this.app.catalog().species || []).map((s) => ({
      id: s.id, name: s.name, boost: roster.has(s.id) ? 500 : 0,
      tag: roster.has(s.id) ? "Opponent's team" : (s.types || []).join('/'),
    }));
  }

  listOptions(key) {
    return (this.app.catalog()[key] || []).map((x) => ({ id: x.id, name: x.name, tag: '' }));
  }

  shell(title, bodyHtml) {
    this.el.innerHTML = `
      <div class="ph"><h3>${esc(title)}</h3>
        <button class="btn btn-sm" data-act="close" title="Close (Esc)">${icon('close')}<span>Close</span></button></div>
      <div class="pb">${bodyHtml}</div>`;
    this.el.querySelector('[data-act="close"]').addEventListener('click', () => this.close());
    return this.el.querySelector('.pb');
  }

  on(sel, fn) {
    this.el.querySelectorAll(sel).forEach((b) => b.addEventListener('click', () => fn(b)));
  }

  // ---------- panels ----------
  render() {
    switch (this.kind) {
      case 'opp': return this.renderOpp(this.arg);
      case 'own': return this.renderOwn(this.arg);
      case 'field': return this.renderField();
      case 'preview': return this.renderPreview(this.arg);
      case 'all': return this.renderAll();
      default: return this.close();
    }
  }

  renderOpp(idx) {
    const mem = this.mem();
    const slot = (mem.opp_slots || [])[idx] || {};
    const sp = slot.species_id;
    const opp = (mem.opp_actives || []).find((o) => o.species_id === sp) || {};
    const boosts = opp.boosts || {};
    const ov = this.overrides();
    const fixed = ov[`opp_slot_${idx}`] !== undefined;
    const title = `Fix: ${slotName(mem, 'opp', idx)}${slot.species ? ` (${slot.species})` : ''}`;
    const body = this.shell(title, `
      <div class="fsec"><h4>Pokémon</h4>
        <div class="inline"><div id="fzSp"></div></div>
        <div class="opts" style="margin-top:6px">
          <button class="btn btn-sm" data-act="vacant">Empty slot</button>
          ${idx === 1 || idx === 0 ? '<button class="btn btn-sm" data-act="commander">Commander (Tatsugiri inside)</button>' : ''}
          ${fixed ? '<button class="btn btn-sm" data-act="auto">Back to auto</button>' : ''}
        </div></div>
      <div class="fsec"><h4>HP</h4>
        <div class="opts">${[100, 75, 50, 25].map((v) => `<button class="btn btn-sm" data-hp="${v}">${v}%</button>`).join('')}
          <button class="btn btn-sm btn-danger" data-hp="0">Fainted</button></div>
        <div class="inline" style="margin-top:6px"><input class="num-in" id="hpIn" type="number" min="0" max="100" placeholder="${slot.hp_pct ?? ''}">
          <button class="btn btn-sm" data-act="hp">Set %</button></div></div>
      <div class="fsec"><h4>Stat stages</h4>
        <div class="boosts">${STATS.map(([k, n]) => `<div class="boost">${n}<b class="num">${boosts[k] > 0 ? '+' : ''}${boosts[k] || 0}</b>
          <div class="inline"><button class="btn btn-sm" data-st="${k}" data-d="-1" aria-label="${n} down">−</button><button class="btn btn-sm" data-st="${k}" data-d="1" aria-label="${n} up">+</button></div></div>`).join('')}</div></div>
      <div class="fsec"><h4>Item and ability</h4>
        <div class="inline"><div id="fzItem"></div><div id="fzAbil"></div></div>
        <div class="note">Seen in battle: ${esc(opp.item || 'no item yet')} · ${esc(opp.ability || 'no ability yet')}</div></div>
      <div class="fsec"><h4>Auto-tracked</h4><div class="note">Status: ${esc(opp.status || 'none')}. Statuses and their side's screens and Tailwind are read from the game only.</div></div>`);
    if (!sp) body.querySelectorAll('[data-hp],[data-st],[data-act="hp"]').forEach((b) => { b.disabled = true; });
    picker(body.querySelector('#fzSp'), {
      placeholder: slot.species || 'Search Pokémon…', options: () => this.speciesOptions(),
      onPick: (m) => this.send({ action: 'set_opp_slot', slot_index: idx, status: 'OCCUPIED', species_id: m.id }, `${capFirst(slotName(this.mem(), 'opp', idx))} is ${m.name}.`),
    });
    picker(body.querySelector('#fzItem'), {
      placeholder: 'Item…', options: () => this.listOptions('items'),
      onPick: (m) => sp && this.send({ action: 'set_opp_meta', species_id: sp, item: m.name }, `${slot.species} holds ${m.name}.`),
    });
    picker(body.querySelector('#fzAbil'), {
      placeholder: 'Ability…', options: () => this.listOptions('abilities'),
      onPick: (m) => sp && this.send({ action: 'set_opp_meta', species_id: sp, ability: m.name }, `${slot.species} has ${m.name}.`),
    });
    this.on('[data-act="vacant"]', () => this.send({ action: 'set_opp_slot', slot_index: idx, status: 'CONFIRMED_VACANT', species_id: null }, `${capFirst(slotName(this.mem(), 'opp', idx))} is empty.`));
    this.on('[data-act="commander"]', () => this.send({ action: 'set_opp_slot', slot_index: idx, status: 'HIDDEN_COMMANDER', species_id: sp && sp.startsWith('tatsugiri') ? sp : 'tatsugiri' }, `${capFirst(slotName(this.mem(), 'opp', idx))} is Commander.`));
    this.on('[data-act="auto"]', () => this.send({ action: 'clear_override', key: `opp_slot_${idx}` }, `${capFirst(slotName(this.mem(), 'opp', idx))} is back to auto.`));
    this.on('[data-hp]', (b) => sp && this.send({ action: 'set_opp_slot', slot_index: idx, status: slot.status || 'OCCUPIED', species_id: sp, hp_pct: Number(b.dataset.hp) }, `${slot.species} at ${b.dataset.hp}%.`));
    this.on('[data-act="hp"]', () => {
      const v = readNumber(this.el.querySelector('#hpIn'));
      if (sp && !Number.isNaN(v)) this.send({ action: 'set_opp_slot', slot_index: idx, status: slot.status || 'OCCUPIED', species_id: sp, hp_pct: Math.max(0, Math.min(100, v)) }, `${slot.species} at ${v}%.`);
    });
    this.on('[data-st]', (b) => sp && this.send({ action: 'set_opp_boost', species_id: sp, stat: b.dataset.st, delta: Number(b.dataset.d) }, `${slot.species} ${b.dataset.st.toUpperCase()} ${Number(b.dataset.d) > 0 ? '+1' : '−1'}.`));
  }

  renderOwn(idx) {
    const mem = this.mem();
    const slot = (mem.own_slots || [])[idx] || {};
    const team = (this.app.catalog().own_team || []);
    const brought = new Set(mem.own_brought || []);
    const fainted = new Set(mem.own_fainted || []);
    const ov = this.overrides();
    const fixed = ov[`own_slot_${idx}`] !== undefined;
    const title = `Fix: ${slotName(mem, 'own', idx)}${slot.species ? ` (${slot.species})` : ''}`;
    const body = this.shell(title, `
      <div class="fsec"><h4>Pokémon in this slot</h4>
        <div class="opts">${team.map((m) => `<button class="btn btn-sm${m.species_id === slot.species_id ? ' on' : ''}" data-sp="${esc(m.species_id)}"${fainted.has(m.species_id) ? ' disabled' : ''}>
          <img src="${iconUrl(m.species_id)}" alt="" width="20" height="20">${esc(m.species)}</button>`).join('')}</div>
        <div class="opts" style="margin-top:6px"><button class="btn btn-sm" data-act="vacant">Empty slot</button>
          ${fixed ? '<button class="btn btn-sm" data-act="auto">Back to auto</button>' : ''}</div></div>
      <div class="fsec"><h4>HP</h4>
        <div class="inline"><input class="num-in" id="hpIn" type="number" min="0" max="${slot.max_hp || 999}" placeholder="${slot.hp ?? ''}">
          <span class="muted">/ ${slot.max_hp ?? '—'}</span><button class="btn btn-sm" data-act="hp">Set</button></div></div>
      <div class="fsec"><h4>Brought (${singlesMem(mem) ? 3 : 4}) and fainted</h4>
        <div class="opts">${team.map((m) => `<button class="btn btn-sm${brought.has(m.species_id) ? ' on' : ''}" data-br="${esc(m.species_id)}">${esc(m.species)}</button>`).join('')}</div>
        <div class="opts" style="margin-top:6px">${team.filter((m) => brought.has(m.species_id)).map((m) => `<button class="btn btn-sm${fainted.has(m.species_id) ? ' btn-danger' : ''}" data-fn="${esc(m.species_id)}">${fainted.has(m.species_id) ? 'Fainted: ' : 'Mark fainted: '}${esc(m.species)}</button>`).join('')}</div></div>
      <div class="fsec"><h4>Auto-tracked</h4><div class="note">Your status and stat stages are read from the game only.</div></div>`);
    this.on('[data-sp]', (b) => this.send({ action: 'set_own_slot', slot_index: idx, status: 'OCCUPIED', species_id: b.dataset.sp }, `${capFirst(slotName(this.mem(), 'own', idx))} is ${b.textContent.trim()}.`));
    this.on('[data-act="vacant"]', () => this.send({ action: 'set_own_slot', slot_index: idx, status: 'CONFIRMED_VACANT', species_id: null }, `${capFirst(slotName(this.mem(), 'own', idx))} is empty.`));
    this.on('[data-act="auto"]', () => this.send({ action: 'clear_override', key: `own_slot_${idx}` }, `${capFirst(slotName(this.mem(), 'own', idx))} is back to auto.`));
    this.on('[data-act="hp"]', () => {
      const v = readNumber(this.el.querySelector('#hpIn'));
      if (slot.species_id && !Number.isNaN(v)) this.send({ action: 'set_own_slot', slot_index: idx, status: 'OCCUPIED', species_id: slot.species_id, hp: v }, `${slot.species} at ${v} HP.`);
    });
    this.on('[data-br]', (b) => {
      const cur = new Set(brought);
      if (cur.has(b.dataset.br)) cur.delete(b.dataset.br);
      else if (cur.size < (singlesMem(this.mem()) ? 3 : 4)) cur.add(b.dataset.br);
      else { this.app.toast(`Already ${singlesMem(this.mem()) ? 3 : 4} brought. Unselect one first.`, true); return; }
      this.send({ action: 'set_own_brought', species_ids: [...cur] }, 'Brought Pokémon updated.');
    });
    this.on('[data-fn]', (b) => this.send({ action: 'toggle_own_fainted', species_id: b.dataset.fn }, 'Fainted list updated.'));
  }

  fieldHtml() {
    const mem = this.mem();
    const ov = this.overrides();
    const own = new Set(mem.own_side_conditions || []);
    const weather = mem.weather || 'None';
    const terrain = mem.terrain || 'None';
    const auto = (key) => (ov[key] !== undefined ? `<button class="btn btn-sm" data-clear="${key}">Back to auto</button>` : '');
    return `
      <div class="fsec"><h4>Field</h4>
        <div class="opts">${WEATHERS.map(([v, n]) => `<button class="btn btn-sm${toId(v) === toId(weather) ? ' on' : ''}" data-w="${v}">${n}</button>`).join('')} ${auto('weather')}</div>
        <div class="opts" style="margin-top:6px">${TERRAINS.map(([v, n]) => `<button class="btn btn-sm${toId(v) === toId(terrain) ? ' on' : ''}" data-t="${v}">${n}</button>`).join('')} ${auto('terrain')}</div>
        <div class="opts" style="margin-top:6px"><button class="btn btn-sm${mem.trick_room ? ' on' : ''}" data-act="tr">Trick Room ${mem.trick_room ? 'on' : 'off'}</button> ${auto('trick_room')}</div></div>
      <div class="fsec"><h4>Your side</h4>
        <div class="opts">${SIDES.map((s) => `<button class="btn btn-sm${own.has(s) ? ' on' : ''}" data-sc="${s}">${s}</button>`).join('')} ${auto('own_side_conditions')}</div>
        <div class="opts" style="margin-top:6px"><button class="btn btn-sm${mem.own_mega_used ? ' on' : ''}" data-act="mega">Mega ${mem.own_mega_used ? 'used' : 'ready'}</button> ${auto('own_mega_used')}</div></div>
      <div class="fsec"><h4>Their side</h4><div class="note">${(mem.opp_side_conditions || []).length ? esc(mem.opp_side_conditions.join(', ')) : 'Nothing seen.'} Auto-tracked from the game.</div></div>`;
  }

  bindField() {
    const mem = this.mem();
    this.on('[data-w]', (b) => this.send({ action: 'set_field', weather: b.dataset.w === 'None' ? null : b.dataset.w }, `Weather: ${b.textContent}.`));
    this.on('[data-t]', (b) => this.send({ action: 'set_field', terrain: b.dataset.t === 'None' ? null : b.dataset.t }, `Terrain: ${b.textContent}.`));
    this.on('[data-act="tr"]', () => this.send({ action: 'set_field', trick_room: !mem.trick_room }, `Trick Room ${mem.trick_room ? 'off' : 'on'}.`));
    this.on('[data-sc]', (b) => this.send({ action: 'set_field', toggle_side_condition: b.dataset.sc }, `${b.dataset.sc} toggled.`));
    this.on('[data-act="mega"]', () => this.send({ action: 'set_field', own_mega_used: !mem.own_mega_used }, `Mega ${mem.own_mega_used ? 'ready' : 'used'}.`));
    this.on('[data-clear]', (b) => this.send({ action: 'clear_override', key: b.dataset.clear }, 'Back to auto.'));
  }

  renderField() {
    this.shell('Fix: field', this.fieldHtml());
    this.bindField();
  }

  renderPreview(index) {
    const mem = this.mem();
    const e = (mem.enemy_team || [])[index] || {};
    const fixed = this.overrides().enemy_team !== undefined;
    const body = this.shell(`Fix: their team, slot ${index + 1}${e.species ? ` (${e.species})` : ''}`, `
      <div class="fsec"><h4>Pokémon</h4><div class="inline"><div id="fzSp"></div></div>
        <div class="opts" style="margin-top:6px">${fixed ? '<button class="btn btn-sm" data-act="auto">Whole team back to auto</button>' : ''}
          ${e.species_id && e.species_id !== 'unknown' ? `<button class="btn btn-sm${e.fainted ? ' btn-danger' : ''}" data-act="faint">${e.fainted ? 'Fainted (undo)' : 'Mark fainted'}</button>` : ''}</div></div>`);
    picker(body.querySelector('#fzSp'), {
      placeholder: e.species || 'Search Pokémon…', options: () => this.speciesOptions(),
      onPick: (m) => this.send({ action: 'set_enemy_team_slot', index, species_id: m.id }, `Their slot ${index + 1} is ${m.name}.`),
    });
    this.on('[data-act="auto"]', () => this.send({ action: 'clear_override', key: 'enemy_team' }, "Their team is back to auto."));
    this.on('[data-act="faint"]', () => this.send({ action: 'toggle_opp_fainted', species_id: e.species_id }, `${e.species} fainted state updated.`));
  }

  renderAll() {
    const st = this.app.state() || {};
    const mem = this.mem();
    const cat = this.app.catalog();
    const pool = cat.team_pool || [];
    const nFixes = Object.keys(this.overrides()).length;
    const body = this.shell('Fix a misread', `
      <div class="fsec"><h4>Your team</h4>
        ${pool.length > 1 ? `<select class="team-select" id="teamSel">${pool.map((t) => `<option value="${esc(t.team_id)}"${t.team_id === cat.active_team_id ? ' selected' : ''}>${esc((t.species || []).join(' / ') || t.label)}</option>`).join('')}</select>`
        : `<div class="note">${esc(mem.active_team_label || '')}</div>`}</div>
      <div class="fsec"><h4>Pokémon on the field</h4><div class="opts">
        ${singlesMem(mem) ? '<button class="btn btn-sm" data-go="opp" data-i="1">Theirs</button><button class="btn btn-sm" data-go="own" data-i="0">Yours</button>'
          : `<button class="btn btn-sm" data-go="opp" data-i="0">Their left</button><button class="btn btn-sm" data-go="opp" data-i="1">Their right</button>
        <button class="btn btn-sm" data-go="own" data-i="0">Your left</button><button class="btn btn-sm" data-go="own" data-i="1">Your right</button>`}</div></div>
      <div class="fsec"><h4>Their team (team preview)</h4><div class="opts">${(mem.enemy_team || []).map((e, i) => `<button class="btn btn-sm" data-go="preview" data-i="${i}">
        ${e.species_id && e.species_id !== 'unknown' ? `<img src="${iconUrl(e.species_id)}" alt="" width="20" height="20">` : '?'} ${esc(e.species || 'Unread')}</button>`).join('') || '<span class="note">Not read yet.</span>'}</div></div>
      ${this.fieldHtml()}
      <div class="fsec"><h4>Everything</h4><div class="opts">
        <button class="btn btn-sm" data-act="recompute">Recompute bot play</button>
        <button class="btn btn-sm btn-danger" data-act="clearall"${nFixes ? '' : ' disabled'}>Clear all ${nFixes || ''} fixes</button></div>
        <div class="note">Fixes stay until you clear them or the next battle starts. Battle ${esc(mem.battle_index ?? '—')}, turn ${esc(mem.turn ?? '—')}, ${esc(st.ui_state || '')}.</div></div>`);
    const sel = body.querySelector('#teamSel');
    if (sel) sel.addEventListener('change', () => this.send({ action: 'select_team', team_id: sel.value }, 'Team switched.'));
    this.on('[data-go]', (b) => this.open(b.dataset.go, Number(b.dataset.i)));
    this.bindField();
    this.on('[data-act="recompute"]', () => this.send({ action: 'recompute' }, 'Recomputed.'));
    this.on('[data-act="clearall"]', () => this.send({ action: 'clear_override', key: 'all' }, 'All fixes cleared.'));
  }
}
