"use strict";
// Only the frozen implementation cohort. Metadata is NOT an effect-support claim.
const fs = require("fs"), crypto = require("crypto");
const {loadEngine} = require("./selfplay_reference_env");
const Sim = loadEngine(process.argv[2]);
const frozen = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const ids = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));
const dex = Sim.Dex.forFormat(frozen.format_id);
const stats = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
const boosts = b => stats.map(s => b?.[s] || 0);
const hash = s => crypto.createHash("sha256").update(s).digest("hex");
const moves = [...new Set(frozen.teams.flatMap(t => t.runtime.flatMap(s => s.moves)))].sort().map(id => {
  const m = dex.moves.get(id), secondaries = m.secondaries || [];
  if (secondaries.length > 1 || secondaries.some(s => s.self || s.onHit)) throw Error("Secondary needs a wider ABI");
  if (m.basePowerCallback && id !== "lowkick") throw Error("Unreviewed variable base power");
  const secondary = secondaries[0];
  if (m.damage || m.damageCallback || m.ohko || m.multihit || m.overrideOffensiveStat || m.overrideDefensiveStat ||
      m.ignoreOffensive || m.ignoreNegativeOffensive || m.ignorePositiveDefensive) throw Error("Unreviewed damage behavior");
  return {id, numeric_id: ids.moves.find(r => r.id === id).numeric_id,
    power: m.basePower, type: ids.types.find(t => t.id === m.type.toLowerCase()).numeric_id,
    physical: m.category === "Physical", ignore_defensive: !!m.ignoreDefensive, low_kick: id === "lowkick",
    accuracy: m.accuracy === true ? 0 : m.accuracy, always: m.accuracy === true, ignore_evasion: !!m.ignoreEvasion,
    recoil: m.recoil || [0, 0], heal: m.heal || [0, 0], primary: boosts(m.boosts), self_boosts: boosts(m.self?.boosts),
    secondary_chance: secondary ? (secondary.chance ?? 100) : -1,
    secondary_status: ({brn: 1, par: 2, psn: 3, tox: 4, slp: 5, frz: 6})[secondary?.status] || 0,
    secondary_flinch: secondary?.volatileStatus === "flinch" ? 1 : 0, secondary_boosts: boosts(secondary?.boosts),
    pending_callbacks: Object.entries(m).filter(([k,v]) => typeof v === "function").map(([name,fn]) => ({name, sha256: hash(String(fn))})),
    target: m.target, priority: m.priority, category: m.category};
});
fs.writeFileSync(process.argv[5], JSON.stringify({schema: "prepared-mechanics-data-v1", format_id: frozen.format_id,
  stats, moves, limit: "Primitive metadata only. Pending callbacks, items, abilities, terrain and lifecycle are not implemented by this export."}, null, 2) + "\n");
