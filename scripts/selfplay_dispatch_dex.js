"use strict";
// Supplement the sealed primitive metadata with reviewed dispatcher flags.
const fs=require("fs");
const {loadEngine}=require("./selfplay_reference_env");
const Sim=loadEngine(process.argv[2]);
const cohort=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
const primitive=JSON.parse(fs.readFileSync(process.argv[4],"utf8"));
const dex=Sim.Dex.forFormat(cohort.format_id);
const rows=primitive.moves.map(row=>{
  const m=dex.moves.get(row.id);
  if (!["normal","any","self","allAdjacentFoes"].includes(m.target)) throw Error("Unreviewed target category");
  return {id:m.id,numeric_id:row.numeric_id,target:m.target,priority:m.priority,
    status:m.category==="Status",contact:!!m.flags.contact,sound:!!m.flags.sound,
    protect:!!m.flags.protect,thaws:!!m.thawsTarget,defrost:!!m.flags.defrost};
});
fs.writeFileSync(process.argv[5],JSON.stringify({schema:"diagnostic-dispatch-data-v1",moves:rows},null,2)+"\n");
