"use strict";
// Static labels from the pinned format dex; no reference battle or actor data.
const fs=require("fs"),{loadEngine}=require("./selfplay_reference_env");
const data=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
const dex=loadEngine(process.argv[2]).Dex.forFormat(data.format_id);
const names=Object.fromEntries(["species","items","abilities","natures","moves","types"].map(k=>[k,Object.fromEntries(data[k].map(r=>[r.id,dex[k].get(r.id).name]))]));
fs.writeFileSync(process.argv[4],JSON.stringify(names)+"\n");
