"use strict";
const fs=require('node:fs'),path=require('node:path'),Module=require('node:module');
let text=fs.readFileSync(path.join(__dirname,'selfplay_closed_driver.js'),'utf8');
for(const [a,b] of [['config/selfplay/closed_driver.json','config/selfplay/rare_protect_driver.json'],['config/selfplay/effects_statistics.json','config/selfplay/rare_protect.json'],['closed-gen5-driver-v1','rare-protect-gen5-driver-v1'],['uniform|ice|protect|focus|freeze','rareprotect']]){
 if(text.split(a).length!==2)throw Error('Rare Protect direct driver drift');text=text.replace(a,b);
}
const anchor='const seen=new Set();for(const r of schedule.games){';
if(text.split(anchor).length!==2)throw Error('Rare Protect row guard drift');
text=text.replace(anchor,anchor+`\n const d=JSON.parse(fs.readFileSync(path.join(ROOT,'config/selfplay/rare_protect.json'),'utf8'));
 if(['teams','permutations','bring','mode'].some(k=>JSON.stringify(r[k])!==JSON.stringify(d[k]))||r.cap!==d.complete_game_cap||r.seed!==d.policy_seed)fail('rare Protect cohort/policy');`);
const m=new Module(__filename,module);m.filename=__filename;m.paths=module.paths;m._compile(text,__filename);module.exports=m.exports;
