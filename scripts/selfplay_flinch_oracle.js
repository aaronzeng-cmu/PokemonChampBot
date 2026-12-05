"use strict";
const Module=require('node:module'),path=require('node:path'),{preflight}=require('./selfplay_flinch_driver');
function source(){let text=require('./selfplay_coverage_oracle').source();
 for(const [a,b] of [['const Gen5=require("./selfplay_effects_state");','const Gen5=require("./selfplay_flinch_state");'],['const initial={mechanics:','const initial={flinch:Gen5.flinch(e),mechanics:'],['boundaries.push({mechanics:','boundaries.push({flinch:Gen5.flinch(e),mechanics:']]){
  if(text.split(a).length!==2)throw Error('Flinch oracle adapter drift');text=text.replace(a,b);
 }return text;
}
if(require.main===module){preflight();const m=new Module(path.join(__dirname,'selfplay_gen5_oracle.js'),module);m.filename=path.join(__dirname,'selfplay_gen5_oracle.js');m.paths=module.paths;m._compile(source(),m.filename);}
module.exports={source};
