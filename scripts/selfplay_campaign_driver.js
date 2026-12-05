"use strict";
const fs=require('node:fs'),path=require('node:path'),Module=require('node:module');
let text=fs.readFileSync(path.join(__dirname,'selfplay_closed_driver.js'),'utf8');
for(const [a,b] of [['config/selfplay/closed_driver.json','config/selfplay/campaign_driver.json'],['config/selfplay/effects_statistics.json','config/selfplay/campaign_statistics.json'],['closed-gen5-driver-v1','campaign-gen5-driver-v1'],['uniform|ice|protect|focus|freeze','burn|freeze|contact|terrain|moonblast']]){
 if(text.split(a).length!==2)throw Error('Campaign direct driver drift');text=text.replace(a,b);
}
const end='}return schedule;';
if(text.split(end).length!==2)throw Error('Campaign seed guard drift');
text=text.replace(end,"}const seeds=schedule.games.map(r=>r.construction_seed.join(','));if(new Set(seeds).size!==seeds.length)fail('repeated constructor seed');return schedule;");
const m=new Module(__filename,module);m.filename=__filename;m.paths=module.paths;m._compile(text,__filename);module.exports=m.exports;
