"use strict";
const Module=require('node:module'),path=require('node:path');
const {preflight}=require('./selfplay_coverage_driver');
function source(){
 let text=require('./selfplay_effects_oracle').source();
 const importOld='const Gen5=require("./selfplay_effects_state");';
 if(text.split(importOld).length!==2)throw Error('Coverage observer import drift');
 text=text.replace(importOld,importOld+'\nconst Coverage=require("./selfplay_coverage_policy");');
 const begin='const random=word(row.seed,n,11+s,0)/2**32;',end='return {decision_id:r.decision_id,codes:pairs[Math.floor(random*pairs.length)]};';
 if(text.split(begin).length!==2||text.split(end).length!==2)throw Error('Coverage choice source drift');
 const a=text.indexOf(begin),b=text.indexOf(end,a)+end.length;
 text=text.slice(0,a)+begin+'\n      const pairs=Coverage.pairs(v,row.mechanics_policy);\n      '+end+text.slice(b);
 return text;
}
if(require.main===module){preflight();const m=new Module(path.join(__dirname,'selfplay_gen5_oracle.js'),module);m.filename=path.join(__dirname,'selfplay_gen5_oracle.js');m.paths=module.paths;m._compile(source(),m.filename);}
module.exports={source};
