"use strict";
// Static source data only. New semantics remain diagnostic, not certified.
const fs=require("fs"),{loadEngine}=require("./selfplay_reference_env");
const Sim=loadEngine(process.argv[2]),cohort=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
const primitive=JSON.parse(fs.readFileSync(process.argv[4],"utf8")),dex=Sim.Dex.forFormat(cohort.format_id);
const names={},genders={};
for(const kind of ["species","items","abilities","natures","moves","types"]){
  names[kind]={};for(const e of dex[kind].all())if(e.exists){names[kind][e.id]=e.name;if(kind==="species")genders[e.id]=e.gender||"";}
}
const moves=primitive.moves.map(row=>{
  const m=dex.moves.get(row.id);
  if(!["normal","any","self","allAdjacentFoes","allySide"].includes(m.target)||m.target==="allySide"&&m.id!=="tailwind")throw Error("Unsupported target semantics");
  return {id:m.id,numeric_id:row.numeric_id,target:m.target,priority:m.priority,status:m.category==="Status",contact:!!m.flags.contact,
    sound:!!m.flags.sound,protect:!!m.flags.protect,thaws:!!m.thawsTarget,defrost:!!m.flags.defrost};
});
fs.writeFileSync(process.argv[5],JSON.stringify({schema:"diversity-static-data-v1",format_id:cohort.format_id,names,genders,moves})+"\n");
