"use strict";
const fs=require('node:fs'),path=require('node:path'),Module=require('node:module');
let text=fs.readFileSync(path.join(__dirname,'selfplay_closed_driver.js'),'utf8');
for(const [a,b] of [['config/selfplay/closed_driver.json','config/selfplay/flinch_driver.json'],['config/selfplay/effects_statistics.json','config/selfplay/flinch_audit.json'],['closed-gen5-driver-v1','flinch-gen5-driver-v1'],['uniform|ice|protect|focus|freeze','burn|freeze|contact|terrain']]){
 if(text.split(a).length!==2)throw Error('Flinch direct driver drift');text=text.replace(a,b);
}
const m=new Module(__filename,module);m.filename=__filename;m.paths=module.paths;m._compile(text,__filename);module.exports=m.exports;
