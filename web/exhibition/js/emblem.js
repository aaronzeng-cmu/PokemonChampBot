// Original creature emblems generated from dex data (types + base stats). No official artwork.
// This module is the only place that draws a Pokémon; swap it to change how creatures look.

export const TYPE_COLORS = {
  Normal: "#a3a08c", Fire: "#f0703a", Water: "#3f8ef0", Grass: "#4fbf5a", Electric: "#f2c230", Ice: "#5fcfd2",
  Fighting: "#c9423a", Poison: "#9b51c6", Ground: "#d29a45", Flying: "#8aa2f0", Psychic: "#f2588c", Bug: "#93b52a",
  Rock: "#b39d58", Ghost: "#6a5cad", Dragon: "#5b4ee8", Dark: "#5a4c44", Steel: "#8aa3b8", Fairy: "#ec8ccd",
  Stellar: "#7fd6e8",
};
const INK_DARK = "#141820";
const INK_LIGHT = "#ffffff";

function luminance(hex) {
  const n = parseInt(hex.slice(1), 16);
  const ch = [n >> 16, (n >> 8) & 255, n & 255].map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
}
const contrast = (a, b) => {
  const [l1, l2] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (l1 + 0.05) / (l2 + 0.05);
};
/** Text colour with the better contrast on a given type colour. */
export function inkOn(hex) {
  return contrast(hex, INK_DARK) >= contrast(hex, INK_LIGHT) ? INK_DARK : INK_LIGHT;
}
export const typeColor = (type) => TYPE_COLORS[type] || "#8a90a0";
export const typeInk = (type) => inkOn(typeColor(type));

function shade(hex, p) {
  const n = parseInt(hex.slice(1), 16);
  const f = (x) => Math.round(Math.max(0, Math.min(255, p < 0 ? x * (1 + p) : x + (255 - x) * p)));
  return `rgb(${f(n >> 16)},${f((n >> 8) & 255)},${f(n & 255)})`;
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Original type glyphs on a 24×24 grid. `ink` is the glyph colour, `hole` the background colour.
const G = {
  Normal: (k, h) => `<circle cx="12" cy="12" r="7" fill="none" stroke="${k}" stroke-width="2.6"/><circle cx="12" cy="12" r="2.6" fill="${k}"/>`,
  Fire: (k) => `<path fill="${k}" d="M12 2c1.6 4 6.5 6.2 6.5 11.5a6.5 6.5 0 0 1-13 0c0-3.2 1.7-4.9 3.2-6.4.2 2.1 1.1 3.2 2.2 3.7C10.6 8 11 5 12 2z"/>`,
  Water: (k) => `<path fill="${k}" d="M12 2.5C9 7.6 5.8 10.6 5.8 14.6a6.2 6.2 0 0 0 12.4 0C18.2 10.6 15 7.6 12 2.5z"/>`,
  Grass: (k, h) => `<path fill="${k}" d="M4.5 19.5C4.5 10.5 10 5 20.5 3.8c-1 10.6-6.6 15.7-16 15.7z"/><path fill="none" stroke="${h}" stroke-width="1.8" stroke-linecap="round" d="M6 18L15.5 8.5"/>`,
  Electric: (k) => `<path fill="${k}" d="M13.5 1.8L4.8 13.4h6.1l-2 8.8 9.3-12.3h-6.2l1.5-8.1z"/>`,
  Ice: (k) => `<g fill="none" stroke="${k}" stroke-width="2.4" stroke-linecap="round"><path d="M12 2.5v19M3.8 7.25l16.4 9.5M3.8 16.75l16.4-9.5"/><path d="M9.6 4.4L12 6.6l2.4-2.2M9.6 19.6L12 17.4l2.4 2.2"/></g>`,
  Fighting: (k) => `<path fill="${k}" d="M12 2.2l2.1 5.3 5.2-2.1-2.1 5.2 5.3 2.1-5.3 2.1 2.1 5.2-5.2-2.1-2.1 5.3-2.1-5.3-5.2 2.1 2.1-5.2-5.3-2.1 5.3-2.1-2.1-5.2 5.2 2.1z"/>`,
  Poison: (k) => `<circle cx="9.5" cy="14.5" r="5.5" fill="${k}"/><circle cx="16.5" cy="8" r="3.6" fill="${k}"/><circle cx="17.5" cy="17.2" r="2.3" fill="${k}"/>`,
  Ground: (k) => `<path fill="${k}" d="M2 19h20l-5.2-9.5-3 4.2-4-7.2L2 19z"/>`,
  Flying: (k) => `<path fill="${k}" d="M2.5 15.5c4.2-.8 7.4-4 9.4-9.2 1.1 3 1.2 5.2.2 7.4 3.1-2.1 6.4-2.4 9.4-1.3-3.2 1-5.3 3.2-6.3 6.3-4.3 1-8.6-.2-12.7-3.2z"/>`,
  Psychic: (k) => `<path fill="none" stroke="${k}" stroke-width="2.4" stroke-linecap="round" d="M12 12.5a1.2 1.2 0 1 1 1.2-1.2 3.4 3.4 0 1 1-3.4-3.4 5.6 5.6 0 1 1-5.6 5.6"/>`,
  Bug: (k, h) => `<ellipse cx="12" cy="14" rx="6.2" ry="7.2" fill="${k}"/><path stroke="${h}" stroke-width="1.6" d="M12 7v14"/><path fill="none" stroke="${k}" stroke-width="2.2" stroke-linecap="round" d="M10 7L7 2.8M14 7l3-4.2"/>`,
  Rock: (k, h) => `<path fill="${k}" d="M7 3.5h8.5l5.5 6.5-3 10.5H7L3 12z"/><path fill="none" stroke="${h}" stroke-width="1.4" d="M7 3.5l3 7.5 8-1M10 11l-3 9.5"/>`,
  Ghost: (k, h) => `<path fill="${k}" d="M5.5 21V11a6.5 6.5 0 0 1 13 0v10l-2.2-2.2-2.2 2.2-2.1-2.2-2.1 2.2-2.2-2.2z"/><circle cx="9.6" cy="11" r="1.6" fill="${h}"/><circle cx="14.4" cy="11" r="1.6" fill="${h}"/>`,
  Dragon: (k, h) => `<path fill="${k}" d="M12 1.8l6.5 9.2L12 22.2 5.5 11z"/><path fill="${h}" d="M12 7.2l2.6 3.9L12 16.4l-2.6-5.3z"/>`,
  Dark: (k) => `<path fill="${k}" d="M15.5 2.5a9.5 9.5 0 1 0 6 16A8.4 8.4 0 0 1 15.5 2.5z"/>`,
  Steel: (k, h) => `<path fill="${k}" d="M12 2l8.7 5v10L12 22l-8.7-5V7z"/><circle cx="12" cy="12" r="3.6" fill="${h}"/>`,
  Fairy: (k) => `<path fill="${k}" d="M12 1.8l2.6 7.6 7.6 2.6-7.6 2.6L12 22.2l-2.6-7.6L1.8 12l7.6-2.6z"/>`,
  Stellar: (k) => `<path fill="${k}" d="M12 2l2.4 6.6L21 9l-5.2 4.3L17.6 21 12 17.2 6.4 21l1.8-7.7L3 9l6.6-.4z"/>`,
};

/** Silhouette from the stat profile, so Pokémon that share a type still look different. */
export function archetype(stats) {
  if (!stats) return "round";
  const { hp = 0, atk = 0, def = 0, spa = 0, spd = 0, spe = 0 } = stats;
  if (spe >= 100 && spe >= Math.max(atk, spa)) return "fast";
  if ((hp + def + spd) / 3 >= (atk + spa + spe) / 3 + 10) return "bulky";
  if (atk >= spa + 20) return "physical";
  if (spa >= atk + 20) return "special";
  return "round";
}
const poly = (n, r, rot) => Array.from({ length: n }, (_, i) => {
  const a = ((rot + (360 / n) * i) * Math.PI) / 180;
  return `${(50 + r * Math.cos(a)).toFixed(1)},${(50 + r * Math.sin(a)).toFixed(1)}`;
}).join(" ");
const SHAPES = {
  round: (attrs) => `<circle cx="50" cy="50" r="34" ${attrs}/>`,
  bulky: (attrs) => `<path d="M50 13 L81 23 V49 C81 69 67 82 50 88 C33 82 19 69 19 49 V23 Z" ${attrs}/>`,
  fast: (attrs) => `<path d="M50 11 L88 50 L50 89 L12 50 Z" stroke-linejoin="round" ${attrs}/>`,
  physical: (attrs) => `<polygon points="${poly(6, 37, -90)}" stroke-linejoin="round" ${attrs}/>`,
  special: (attrs) => `<polygon points="${poly(8, 37, -67.5)}" stroke-linejoin="round" ${attrs}/>`,
};

const polar = (r, deg) => {
  const a = (deg * Math.PI) / 180;
  return [50 + r * Math.cos(a), 50 + r * Math.sin(a)];
};

/**
 * Monogram text: two Latin letters of the English base name, or the first two characters of the
 * localized name (without a Mega prefix) for Chinese and Japanese.
 */
export function monogram(localizedName, englishName, lang) {
  if (lang && lang !== "en" && localizedName) {
    const clean = String(localizedName).replace(/^(超级|超級|メガ)/, "").replace(/[（(].*$/, "");
    return [...clean].slice(0, 2).join("");
  }
  return String(englishName || localizedName || "?").split("-")[0].slice(0, 2);
}

let uid = 0;
/**
 * @param {object} mon  { types: string[], base_stats|baseStats?: {...} }
 * @param {object} opts { label: accessible name, mono: monogram text, mega: bool, size: css size }
 */
export function emblemSvg(mon, opts = {}) {
  const types = (mon && mon.types && mon.types.length ? mon.types : ["Normal"]);
  const stats = (mon && (mon.base_stats || mon.baseStats)) || null;
  const c1 = typeColor(types[0]);
  const c2 = typeColor(types[1] || types[0]);
  const ink = inkOn(c1);
  const id = `em${++uid}`;
  const shape = SHAPES[archetype(stats)];
  let ticks = "";
  if (stats) {
    ["hp", "atk", "def", "spe", "spd", "spa"].forEach((k, i) => {
      const v = Math.min(1, (stats[k] || 0) / 150);
      const deg = -90 + i * 60;
      const [x0, y0] = polar(43, deg);
      const [x1, y1] = polar(44.5 + v * 4.5, deg);
      ticks += `<path d="M${x0.toFixed(1)} ${y0.toFixed(1)}L${x1.toFixed(1)} ${y1.toFixed(1)}" stroke="${c1}" stroke-width="3.4" stroke-linecap="round"/>`;
    });
  }
  const dual = types[1] && types[1] !== types[0];
  const mega = opts.mega
    ? `<circle cx="50" cy="50" r="47.5" fill="none" stroke="url(#${id}m)" stroke-width="2.6" stroke-dasharray="5 3"/>`
    : "";
  const mono = opts.mono ? esc(opts.mono) : "";
  const monoW = mono ? Math.max(24, Math.min(46, 9 + [...String(opts.mono)].length * 10)) : 0;
  return `<svg viewBox="0 0 100 100" role="img" aria-label="${esc(opts.label || "")}" class="emblem">
  <defs>
    <radialGradient id="${id}g" cx="38%" cy="30%" r="78%"><stop offset="0" stop-color="${shade(c1, 0.18)}"/><stop offset="1" stop-color="${shade(c1, -0.38)}"/></radialGradient>
    <linearGradient id="${id}m" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stop-color="#ff7ad9"/><stop offset=".35" stop-color="#ffd36e"/><stop offset=".7" stop-color="#41e3c2"/><stop offset="1" stop-color="#7a8cff"/></linearGradient>
    <clipPath id="${id}c">${shape("")}</clipPath>
    <clipPath id="${id}h"><path d="M100 0 L100 100 L0 100 Z"/></clipPath>
  </defs>
  ${mega}${ticks}
  ${shape(`fill="url(#${id}g)"`)}
  ${dual ? `<g clip-path="url(#${id}c)"><path d="M100 46 L100 100 L46 100 Z" fill="${c2}"/></g>` : ""}
  ${shape(`fill="none" stroke="${c1}" stroke-width="6"`)}
  ${dual ? `<g clip-path="url(#${id}h)">${shape(`fill="none" stroke="${c2}" stroke-width="6"`)}</g>` : ""}
  ${shape(`fill="none" stroke="rgba(255,255,255,.35)" stroke-width="1"`)}
  <g transform="translate(35 21) scale(1.25)">${(G[types[0]] || G.Normal)(ink, c1)}</g>
  ${mono ? `<rect x="${50 - monoW / 2}" y="60" width="${monoW}" height="17" rx="8.5" fill="rgba(10,14,24,.62)"/>
  <text x="50" y="72.6" text-anchor="middle" font-size="12" font-weight="800" fill="#fff" style="font-family:var(--font)">${mono}</text>` : ""}
</svg>`;
}

/** A small coloured pill with the (localized) type name; text colour meets contrast on every type. */
export function typePill(type, label) {
  return `<span class="type-pill" style="background:${typeColor(type)};color:${typeInk(type)}">${esc(label || type)}</span>`;
}
