"use strict";
// Original uninstrumented reference replay; observations, logs and cursor independently checked.
const fs=require('node:fs'),readline=require('node:readline'),{isDeepStrictEqual}=require('node:util');
const {ReferenceBattle,loadEngine}=require('./selfplay_reference_env');
const build=JSON.parse(fs.readFileSync(process.argv[2])),schedule=JSON.parse(fs.readFileSync(process.argv[3]));
const cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path)),Sim=loadEngine(build.engine_root);
const result={games:0,boundaries:0,view_perspectives:0,errors:[]},limit=Number(process.argv[6]||8);
function equal(a,b,label){if(!isDeepStrictEqual(a,b))throw Error(label);}
function semantic(a){return {kind:a.kind==='pass'?0:a.kind==='switch'?2:1,slot:a.kind==='switch'?+a.roster_id.slice(1):a.kind==='move'?(a.move_id==='struggle'?4:a.move_slot-1):0,target:a.target||0,mega:+(a.mechanic==='mega')};}
function check(e,frame,label){
 equal(e.views(),frame.views,label+' views');result.view_perspectives+=2;
 const lines=e.battle.log.map(s=>/^\|t:\|\d+$/.test(s)?'|t:|<wall-clock>':s);
 equal({schema:'native-logging-v1',lines,sent_log_pos:e.battle.sentLogPos},frame.logging.state,label+' log');
 equal(e.battle.prng.rng.seed,frame.gen5.cursor,label+' RNG cursor');
}
(async()=>{
 const input=fs.createReadStream(process.argv[4]),reader=readline.createInterface({input,crlfDelay:Infinity});
 try{
  for await(const line of reader){
   const ref=JSON.parse(line),row=schedule.games.find(r=>r.id===ref.id);
   const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:row.teams.map((n,s)=>row.permutations[s].map(i=>cohort.teams[n].runtime[i])),seed:row.construction_seed,information_mode:row.mode});
   check(e,ref.preview,ref.id+' preview');
   const entry=e.step(e.views().map((v,s)=>({decision_id:v.request.decision_id,order:row.bring.slice(s*4,s*4+4).map(i=>'r'+i)})));
   if(!entry.accepted)throw Error('entry rejected');check(e,ref.initial,ref.id+' entry');
   for(const [i,frame] of ref.boundaries.entries()){
    const choices=e.views().map((v,s)=>{
     const r=v.request;if(!r.requires_action)return null;
     const codes=r.slots.map((xs,slot)=>xs.find(a=>isDeepStrictEqual(semantic(a),frame.choices[s*2+slot]))?.code);
     if(codes.some(x=>x===undefined))throw Error(ref.id+' illegal choice '+i);
     return {decision_id:r.decision_id,codes};
    });
    const step=e.step(choices);if(!step.accepted)throw Error('step rejected');
    equal(step.rewards,frame.rewards,ref.id+' rewards '+i);check(e,frame,ref.id+' boundary '+i);result.boundaries++;
   }
   equal(e.battle.ended,true,'complete');equal(e.battle.winner||null,ref.winner,'winner');result.games++;
   if(result.games===limit)break;
  }
  if(result.games!==limit)throw Error('Missing complete transcripts');
 }catch(e){result.errors.push(e.stack);process.exitCode=1;}
 finally{reader.close();input.destroy();fs.writeFileSync(process.argv[5],JSON.stringify(result,null,2),{flag:'wx'});console.log(JSON.stringify(result));}
})();
