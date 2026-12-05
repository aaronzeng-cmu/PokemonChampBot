"use strict";
const fs = require("fs");
const {loadEngine} = require("./selfplay_reference_env");
const Sim = loadEngine(process.argv[2]), config = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const dex = Sim.Dex.forFormat(config.format_id);
const admitted = [["Annihilape","Inner Focus"],["Banette","Insomnia"],["Chandelure","Flash Fire"],
  ["Cofagrigus","Mummy"],["Gardevoir","Synchronize"],["Sableye","Keen Eye"]];
if (JSON.stringify(config.domain.map(s=>[s.species,s.ability]))!==JSON.stringify(admitted) ||
    JSON.stringify(config.moves)!==JSON.stringify(["nightshade","protect"])) throw Error("Unsupported prototype recipe domain");
const sets = config.domain.map((row, i) => ({...row, name: `r${i}`, level: 50, gender: "M", nature: "Hardy", item: "",
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}, moves: config.moves}));
const errors = new Sim.TeamValidator(config.format_id).validateTeam(sets) || [];
if (errors.length) throw Error(errors.join("; "));
const battle = new Sim.Battle({formatid: config.format_id, seed: [1, 2, 3, 4], p1: {name: "p1", team: sets}, p2: {name: "p2", team: sets}});
if (battle.ruleTable.has("levelclausemod")) throw Error("Prototype requires Champions fixed-level stat rule");
const species = sets.map((set, i) => ({numeric_id: i, id: dex.species.get(set.species).id, set,
  base_stats: dex.species.get(set.species).baseStats, types: dex.species.get(set.species).types,
  reference_stats: battle.sides[0].pokemon[i].baseStoredStats, reference_max_hp: battle.sides[0].pokemon[i].maxhp}));
const moves = config.moves.map(name => {const m = dex.moves.get(name);return {id: m.id, base_pp: m.pp, reference_pp: battle.sides[0].pokemon[0].moveSlots.find(s => s.id === m.id).maxpp};});
fs.writeFileSync(process.argv[4], JSON.stringify({format_id: config.format_id, species, moves}, null, 2) + "\n");
