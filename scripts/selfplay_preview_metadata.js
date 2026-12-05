"use strict";
// Static pinned Dex data only. No reference battle or outcome is exported.
const fs = require("fs"), {loadEngine} = require("./selfplay_reference_env");
const Sim = loadEngine(process.argv[2]);
const cohort = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const dex = Sim.Dex.forFormat(cohort.format_id), names = {}, genders = {};
for (const kind of ["species", "items", "abilities", "natures", "moves"]) {
  names[kind] = {};
  for (const team of cohort.teams) for (const s of team.runtime) {
    const values = kind === "moves" ? s.moves : [s[{species:"species", items:"item", abilities:"ability", natures:"nature"}[kind]]];
    for (const value of values.filter(Boolean)) {
      const effect = dex[kind].get(value);
      if (!effect.exists) throw Error("Unknown selected static effect");
      names[kind][effect.id] = effect.name;
      if (kind === "species") genders[effect.id] = effect.gender || "";
    }
  }
}
fs.writeFileSync(process.argv[4], JSON.stringify({schema:"preview-static-dex-v1", format_id:cohort.format_id, names, genders}) + "\n");
