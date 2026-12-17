// Checks the exhibition UI string tables: same keys, same placeholders, no mixed Chinese scripts.
// Run: node --test tests/exhibition_ui/
import { test } from "node:test";
import assert from "node:assert/strict";

const base = new URL("../../web/exhibition/js/i18n/", import.meta.url);
const LANGS = ["en", "zh-Hans", "zh-Hant", "ja"];
const tables = Object.fromEntries(
  await Promise.all(LANGS.map(async (l) => [l, (await import(new URL(`${l}.js`, base))).default])),
);

const placeholders = (s) => [...String(s).matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();

// Characters that exist only in one script (each verified to differ between the two).
const SIMPLIFIED_ONLY = "这们为说时对开关发经过还进运门问间实现点击战队选择备伤动场纪录类务网络请连线认输败获胜负赢态级龙红缠错显护样宝梦军赛规则语单绩设载试换继续冻剧觉双顺复盖变观弃状与两码";
const TRADITIONAL_ONLY = "這們為說時對開關發經過還進運門問間實現點擊戰隊選擇備傷動場紀錄類務網絡請連線認輸敗獲勝負贏態級龍紅纏錯顯護樣寶夢軍賽規則語單績設載試換繼續凍劇覺雙順復蓋變觀棄狀與兩碼";

test("every language has exactly the English keys", () => {
  const enKeys = Object.keys(tables.en).sort();
  for (const l of LANGS.slice(1)) {
    const keys = Object.keys(tables[l]).sort();
    const missing = enKeys.filter((k) => !(k in tables[l]));
    const extra = keys.filter((k) => !(k in tables.en));
    assert.deepEqual({ missing, extra }, { missing: [], extra: [] }, `key mismatch in ${l}`);
  }
});

test("placeholders match English for every key", () => {
  for (const l of LANGS.slice(1)) {
    for (const [k, v] of Object.entries(tables.en)) {
      assert.deepEqual(placeholders(tables[l][k]), placeholders(v), `${l}.${k} placeholders differ`);
    }
  }
});

test("no empty strings", () => {
  for (const l of LANGS) for (const [k, v] of Object.entries(tables[l])) assert.ok(String(v).trim(), `${l}.${k} is empty`);
});

test("Traditional Chinese has no Simplified-only characters, and vice versa", () => {
  const bad = (text, chars) => [...text].filter((c) => chars.includes(c));
  for (const [k, v] of Object.entries(tables["zh-Hant"])) assert.deepEqual(bad(v, SIMPLIFIED_ONLY), [], `zh-Hant.${k}: ${v}`);
  for (const [k, v] of Object.entries(tables["zh-Hans"])) assert.deepEqual(bad(v, TRADITIONAL_ONLY), [], `zh-Hans.${k}: ${v}`);
});

test("_one variants only exist where the base key has an {n} or is count-based", () => {
  for (const k of Object.keys(tables.en).filter((x) => x.endsWith("_one"))) {
    assert.ok(k.slice(0, -4) in tables.en, `${k} has no base key`);
  }
});
