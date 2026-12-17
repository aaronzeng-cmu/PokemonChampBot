// UI language: detection, string lookup, and game-name lookup from the server's /api/dex.
import en from "./i18n/en.js";
import zhHans from "./i18n/zh-Hans.js";
import zhHant from "./i18n/zh-Hant.js";
import ja from "./i18n/ja.js";

const TABLES = { en, "zh-Hans": zhHans, "zh-Hant": zhHant, ja };
export const LANGS = [
  { code: "en", label: "English" },
  { code: "zh-Hans", label: "简体中文" },
  { code: "zh-Hant", label: "繁體中文" },
  { code: "ja", label: "日本語" },
];
const STORAGE_KEY = "vgc_exhibition_lang";
let current = "en";
let dex = null; // /api/dex body for the current language

/** URL ?lang= wins, then the saved choice, then the browser's languages, then English. */
export function detectLang() {
  const fromUrl = new URLSearchParams(location.search).get("lang");
  if (fromUrl && TABLES[fromUrl]) return fromUrl;
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved && TABLES[saved]) return saved;
  } catch { /* storage blocked */ }
  for (const raw of navigator.languages || [navigator.language || "en"]) {
    const l = String(raw).toLowerCase();
    if (l.startsWith("zh")) {
      return /hant|-tw|-hk|-mo/.test(l) ? "zh-Hant" : "zh-Hans";
    }
    if (l.startsWith("ja")) return "ja";
    if (l.startsWith("en")) return "en";
  }
  return "en";
}

export function setLang(code) {
  current = TABLES[code] ? code : "en";
  document.documentElement.lang = current;
  try { localStorage.setItem(STORAGE_KEY, current); } catch { /* ignore */ }
}
export const getLang = () => current;

/** t("key", {n: 2}) — uses "key_one" when n === 1 and that key exists; falls back to English. */
export function t(key, vars = {}) {
  const table = TABLES[current];
  let s;
  if (vars.n === 1) s = table[`${key}_one`] ?? en[`${key}_one`];
  s = s ?? table[key] ?? en[key] ?? key;
  return String(s).replace(/\{(\w+)\}/g, (_, k) => (vars[k] !== undefined ? String(vars[k]) : `{${k}}`));
}

export function setDex(body) { dex = body; }
export const getDex = () => dex;

const toId = (s) => String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");

/** Localized game name by kind ("species"|"moves"|"items"|"abilities") and id or English name. */
export function gameName(kind, idOrName, fallback) {
  if (!idOrName) return fallback || "";
  const entry = dex && dex[kind] && dex[kind][toId(idOrName)];
  if (entry && entry.name) return entry.name;
  return fallback || String(idOrName);
}
export const typeName = (type) => (dex && dex.types && dex.types[type]) || type;
export const moveInfo = (id) => (dex && dex.moves && dex.moves[toId(id)]) || null;
export const speciesInfo = (id) => (dex && dex.species && dex.species[toId(id)]) || null;
export { toId };
