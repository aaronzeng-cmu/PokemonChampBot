// Small shared helpers for the Switch Play window. No framework, no build step.

export function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function iconUrl(key) {
  const k = String(key || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  return k ? `/api/switch_play/icon/${k}.png` : '';
}

export function toId(name) {
  return String(name || '').toLowerCase().replace(/[^a-z0-9]/g, '');
}

export function pct(v, digits = 0) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return `${Number(v).toFixed(digits)}%`;
}

export function range(lo, hi) {
  if (lo === null || lo === undefined || hi === null || hi === undefined) return '—';
  const a = Math.round(Number(lo));
  const b = Math.round(Number(hi));
  return a === b ? `${a}%` : `${a}–${b}%`;
}

export async function fetchJSON(url, { timeoutMs = 2500, ...opts } = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, { cache: 'no-store', signal: ctrl.signal, ...opts });
    if (res.status === 304) return { status: 304, body: null };
    const body = res.headers.get('content-type')?.includes('json') ? await res.json() : null;
    return { status: res.status, body };
  } finally {
    clearTimeout(timer);
  }
}

// Inline SVG icons (currentColor), so nothing depends on emoji fonts.
const ICONS = {
  sound: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13"/></svg>',
  mute: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="m16 9 5 6M21 9l-5 6"/></svg>',
  wrench: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L3 18v3h3l6.3-6.3a4 4 0 0 0 5.4-5.4l-2.5 2.5-2.4-.6-.6-2.4z"/></svg>',
  expand: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>',
  pencil: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h4L19 9l-4-4L4 16v4z"/></svg>',
  warn: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3 2 20h20L12 3z"/><path d="M12 10v4M12 17v.5"/></svg>',
  close: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  pin: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 4h6l-1 6 3 3H7l3-3-1-6zM12 13v7"/></svg>',
  sun: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.4 1.4M17.6 17.6 19 19M5 19l1.4-1.4M17.6 6.4 19 5"/></svg>',
  rain: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M7 15a5 5 0 1 1 9.6-2H18a3 3 0 0 1 0 6H8"/><path d="M8 21l1-2M12 21l1-2M16 21l1-2"/></svg>',
  snow: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 2v20M4 7l16 10M20 7 4 17"/></svg>',
  sand: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 8h12a3 3 0 1 0-3-3M3 12h16a3 3 0 1 1-3 3M3 16h8"/></svg>',
  terrain: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M2 19l6-9 4 6 3-4 7 7H2z"/></svg>',
  clock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
  shield: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6l-8-3z"/></svg>',
  wind: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 8h11a3 3 0 1 0-3-3M3 12h16M3 16h11a3 3 0 1 1-3 3"/></svg>',
  plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>',
};

export function icon(name) {
  return `<span class="ico" aria-hidden="true">${ICONS[name] || ''}</span>`;
}

export function hydrateIcons(root = document) {
  root.querySelectorAll('[data-ico]').forEach((el) => {
    if (!el.innerHTML) el.innerHTML = ICONS[el.dataset.ico] || '';
  });
}

// Fuzzy scorer (same behaviour as the Switch advisor HUD's picker).
export function fuzzyScore(query, target) {
  const q = String(query).toLowerCase().replace(/[^a-z0-9]/g, '');
  if (!q) return 1;
  const tRaw = String(target).toLowerCase();
  const t = tRaw.replace(/[^a-z0-9]/g, '');
  if (t === q) return 1000;
  if (t.startsWith(q)) return 850 - t.length;
  const words = tRaw.split(/[\s\-']+/).filter(Boolean);
  for (const w of words) if (w.startsWith(q)) return 750 - t.length;
  const initials = words.map((w) => w[0]).join('');
  if (initials.startsWith(q) && q.length >= 2) return 720 - t.length;
  const sub = t.indexOf(q);
  if (sub >= 0) return 600 - sub * 4 - t.length;
  let qi = 0; let gaps = 0; let last = -1;
  for (let ti = 0; ti < t.length && qi < q.length; ti++) {
    if (t[ti] === q[qi]) { if (last >= 0) gaps += ti - last - 1; last = ti; qi++; }
  }
  return qi === q.length ? Math.max(10, 420 - gaps * 8 - t.length) : 0;
}
