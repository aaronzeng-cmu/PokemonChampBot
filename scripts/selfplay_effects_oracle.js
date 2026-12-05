"use strict";
const fs=require('node:fs'),Module=require('node:module'),path=require('node:path');
const {preflight}=require('./selfplay_closed_driver');
function source(){
 let text=require('./selfplay_stochastic_oracle').source();
 const edits=[['const Gen5=require("./selfplay_stochastic_state");','const Gen5=require("./selfplay_effects_state");'],
  ['const preview={gen5:','const preview={constructor_genders:e.battle.sides.map(s=>s.pokemon.map(p=>p.gender)),gen5:'],
  ["focus:['focusblast','headsmash','dracometeor']}","focus:['focusblast','headsmash','dracometeor'],freeze:['icebeam']}"],
  ["(wanted.includes(a?.move_id)?8:0)+(a?.kind==='move'?1:0)","(wanted.includes(a?.move_id)?8:row.mechanics_policy==='freeze'&&a?.move_id==='protect'?4:row.mechanics_policy==='freeze'&&a?.move_id==='recover'?2:0)+(a?.kind==='move'?1:0)"]];
 for(const [old,next] of edits){if(text.split(old).length!==2)throw Error('Applied oracle source drift');text=text.replace(old,next);}return text;
}
if(require.main===module){preflight();const m=new Module(path.join(__dirname,'selfplay_gen5_oracle.js'),module);m.filename=path.join(__dirname,'selfplay_gen5_oracle.js');m.paths=module.paths;m._compile(source(),m.filename);}
module.exports={source};
