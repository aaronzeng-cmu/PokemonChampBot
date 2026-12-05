"use strict";
// Targeted chance continuation through the unchanged legal turn-limit cases.
const fs=require('fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
const Q=require('./selfplay_chance_state'),{normalize}=require('./selfplay_logging_state'),{project}=require('./selfplay_general_observation');
const build=JSON.parse(fs.readFileSync(process.argv[2])),row=JSON.parse(fs.readFileSync(process.argv[3])).games[0],Sim=loadEngine(build.engine_root);
const cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path)),dex=JSON.parse(fs.readFileSync(build.artifacts['dex.json'].path));
const teams=row.teams.map((n,s)=>row.permutations[s].map(i=>cohort.teams[n].runtime[i])),capture=Q.beginStartup(Sim,build.engine_root);
const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams,seed:row.construction_seed,information_mode:row.mode});capture.constructed(e);
const output=fs.openSync(process.argv[4],'wx'),emit=x=>fs.writeSync(output,JSON.stringify(x)+'\n');
emit({stage:'preview',chance:{startup:capture.preview(e),semantic:null}});capture.enter(e);
e.step(e.views().map((v,s)=>({decision_id:v.request.decision_id,order:row.bring.slice(s*4,s*4+4).map(n=>'r'+n)})));
const startup=capture.finish(e),b=e.battle;let channel=7,fieldEvent='',trace=[],counters={7:0,8:0,9:0,10:0};
const oldSort=b.speedSort,oldField=b.fieldEvent;
b.fieldEvent=function(event,...args){const old=fieldEvent;fieldEvent=event;try{return oldField.call(this,event,...args);}finally{fieldEvent=old;}};
b.speedSort=function(...args){const old=channel,caller=new Error().stack.split('\n')[2];channel=/BattleQueue\.sort/.test(caller)?8:fieldEvent==='Residual'&&/Battle\.fieldEvent/.test(caller)?9:10;try{return oldSort.apply(this,args);}finally{channel=old;}};
function mix(x){x=(x^(x>>>16))>>>0;x=Math.imul(x,0x7feb352d)>>>0;x=(x^(x>>>15))>>>0;x=Math.imul(x,0x846ca68b)>>>0;return (x^(x>>>16))>>>0;}
function word(seed,turn,ch,n){return mix(seed^mix(turn^0x9e3779b9)^mix(0x85ebca6b)^mix(0xc2b2ae35)^mix(ch^0x27d4eb2f)^mix(n^0x165667b1));}
b.prng.rng.next=()=>{const occurrence=counters[channel]++,v=word(row.seed,b.turn,channel,occurrence);trace.push({channel,occurrence,word:v});return v;};Q.attachChance(e,startup,()=>trace,()=>channel);
emit({stage:'initial',chance:Q.chanceState(e)});
for(let n=0;n<row.cap&&!b.ended;n++){
 if(b.requestState==='move'){trace=[];counters={7:0,8:0,9:0,10:0};}
 const views=e.views(),choices=views.map(v=>{const r=v.request;if(!r.requires_action)return null;const pairs=r.legal_pairs.filter(cs=>cs.every((code,slot)=>r.slots[slot].find(a=>a.code===code)?.kind==='switch'));if(!pairs.length)throw Error('No legal all-switch continuation');return {decision_id:r.decision_id,codes:pairs[0]};});
 const semantic=choices.flatMap((c,s)=>c?c.codes.map((code,slot)=>{const a=views[s].request.slots[slot].find(a=>a.code===code);return {kind:2,slot:+a.roster_id.slice(1),target:0,mega:0};}):[{kind:0,slot:0,target:0,mega:0},{kind:0,slot:0,target:0,mega:0}]);
 const result=e.step(choices);if(!result.accepted)throw Error('Unexpected correction');emit({stage:'boundary',n,choices:semantic,chance:Q.chanceState(e),trace,rewards:result.rewards,turn:b.turn,terminal:b.ended});
}
if(!b.ended||b.turn!==1001||b.winner)throw Error('Incomplete automatic tie');
function actor(view){const a=project(view,dex);a.observation.context=Buffer.from(a.observation.context).toString('base64');return a;}
emit({stage:'end',turn:b.turn,views:e.views(),actors:e.views().map(actor),logging:{schema:'native-logging-v1',lines:normalize(b.log),sent_log_pos:b.sentLogPos}});
Q.closeChance(e);fs.closeSync(output);
