"use strict";
// Original pinned battle + PRNG. Only post-entry next() is optionally observed.
// This diagnostic deliberately makes no connected future-state/omission claim.
const fs=require("fs"),{loadEngine,ReferenceBattle}=require("./selfplay_reference_env"),{project}=require("./selfplay_general_observation");
const Sim=loadEngine(process.argv[2]),cohort=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
const dex=JSON.parse(fs.readFileSync(process.argv[4],"utf8")),schedule=JSON.parse(fs.readFileSync(process.argv[5],"utf8"));
const Deps=require('./selfplay_diversity_certification_dependencies');
const Mechanics=require('./selfplay_diversity_mechanics_state');
const Historical=require('./selfplay_diversity_historical_state');
const Policy=require('./selfplay_diversity_integration_policy');
const Sparse=require('./selfplay_sparse_coverage_policy');
const Connected=require('./selfplay_diversity_connected_state'),Forward=require('./selfplay_forward_state');
const Logs=require('./selfplay_logging_state'),CB=require('./selfplay_callback_state');
const {retentionState}=require('./selfplay_retention_state'),{constructorState}=require('./selfplay_constructor_state');
const {beginStartup,bounds,roleFor}=require('./selfplay_chance_state');
const build=JSON.parse(fs.readFileSync(process.argv[7],'utf8'));
const enabled=schedule.certification!==false;
const ids=Object.fromEntries(["species","moves","items","abilities","types","natures"].map(k=>[k,Object.fromEntries(dex[k].map(r=>[r.id,r.numeric_id]))]));
const stats=["atk","def","spa","spd","spe","accuracy","evasion"],statuses=["","brn","par","psn","tox","slp","frz","fnt"];
function semantic(a){return {kind:a.kind==="pass"?0:a.kind==="switch"?2:1,slot:a.kind==="switch"?+a.roster_id.slice(1):a.kind==="move"?(a.move_id==="struggle"?4:a.move_slot-1):0,target:a.target||0,mega:+(a.mechanic==="mega")};}
function actor(v){const a=project(v,dex);a.observation.context=Buffer.from(a.observation.context).toString("base64");return a;}
function run(row){
 const teams=row.teams.map((n,s)=>row.permutations[s].map(i=>cohort.teams[n].runtime[i]));
 const construction=enabled?beginStartup(Sim,process.argv[2]):null;const words=[];let mechanics=null;
 const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams,seed:row.construction_seed,information_mode:row.mode});
 construction?.constructed(e);
 if(enabled&&row.mechanic_audit!==false)mechanics=Mechanics.attach(e,e.battle.sides.flatMap(s=>s.pokemon),()=>words);
 if(enabled)Connected.load(e,cohort,build);
 if(enabled){if(!row.audit_rng)throw Error('Certification requires original-word audit');Deps.loadDependencies(e,cohort,build);Logs.attachLogging(e);mechanics?.bindOuter();}
 const guardRejections=enabled?Deps.perturbDependencies(e,'combined')+Deps.perturbDiversityDefinitions(e)+Connected.guardRejections(e):0;
 let startup=null,semanticDraws=[];
 function proof(entry){if(!enabled)return null;
   const protocol={schema:'native-diversity-certification-protocol-v1',dependencies:Deps.guardDependencies(e),logging:Logs.loggingState(e),startup:startup||construction.preview(e)};
   const state=entry?{schema:'native-diversity-certification-state-v1',retention:retentionState(e,all,ids),callbacks:CB.callbackMetadata(e,all),constructor:constructorState(e,ids),effects:effects()}:null;
   return {protocol,state,semantic:[...semanticDraws],logging_audit:Logs.loggingAudit(e),guard_rejections:guardRejections,connected:entry?Connected.state(e,all,ids,counters):null,live_queue_marker_controls:entry?Connected.queueMarkerControls(e):0,mechanic_events:entry&&mechanics?mechanics.state():null};
 }
 const preview={views:e.views(),actors:e.views().map(actor),proof:proof(false),constructor_genders:e.battle.sides.map(s=>s.pokemon.map(p=>p.gender))};
 construction?.enter(e);
 e.step(e.views().map((v,s)=>({decision_id:v.request.decision_id,order:row.bring.slice(s*4,s*4+4).map(n=>"r"+n)})));
 if(enabled)startup=construction.finish(e);
 const b=e.battle,all=e.rosters.flatMap((xs,s)=>xs.map(r=>b.sides[s].pokemon.find(p=>p.set.name===r.id)||null));
 let historical=null;
 const entry=[...b.prng.rng.seed];let channel=7,fieldEvent='',counters={7:0,8:0,9:0,10:0};
 if(row.audit_rng){const original=b.prng.rng.next;b.prng.rng.next=function(){const value=original.call(this);words.push(value);counters[channel]++;historical?.word(value);return value;};}
 if(enabled){
   const random=b.prng.random;
   Forward.installForwardOrdering(e,all,()=>[],()=>channel,x=>channel=x);Forward.installForwardResidual(e);
   b.prng.random=function(from,to){const [a,z]=bounds(from,to),role=roleFor(e,channel,new Error().stack),before=words.length;
     const result=random.call(this,from,to);if(words.length!==before+1)throw Error('Original draw cardinality changed');
     semanticDraws.push({channel,occurrence:counters[channel]-1,word:words.at(-1),role,from:a,to:z,result});mechanics?.draw(semanticDraws.at(-1));return result;};
 }
 if(enabled&&row.historical_audit===true)historical=Historical.attach(e,()=>semanticDraws);
 function effects(){
   for(const side of b.sides)for(const [id,v] of Object.entries(side.sideConditions)){
     const keys=Reflect.ownKeys(v).sort();if(id!=='tailwind'||JSON.stringify(keys)!==JSON.stringify(['duration','effectOrder','id','source','sourceSlot','target']))throw Error('Unclassified side effect field');
     if(keys.some(k=>!('value' in Object.getOwnPropertyDescriptor(v,k)))||v.id!==id||v.target!==side||!all.includes(v.source)||v.source.side!==side||
       !Number.isInteger(v.duration)||v.duration<1||v.duration>4||!Number.isInteger(v.effectOrder)||v.effectOrder<0||v.effectOrder>=b.effectOrder||
       ![side.id+'a',side.id+'b'].includes(v.sourceSlot))throw Error('Invalid side effect state');
   }
   return {schema:"native-diversity-effects-v1",sides:b.sides.map(s=>Object.fromEntries(Object.entries(s.sideConditions).map(([id,v])=>{
   const result={};for(const [k,x] of Object.entries(v))result[k]=k==="target"?b.sides.indexOf(x):k==="source"?all.indexOf(x):x;
   return [id,result];}))),active_speeds:all.map(p=>p&&b.sides.some(s=>s.active.includes(p))?p.getStat("spe"):null)};}
 function state(){
   return {turn:b.turn,phase:b.ended?4:b.requestState==="switch"?(b.queue.list.some(a=>a.choice==="residual")?3:2):1,
    terrain:b.field.terrain==="grassyterrain"?1:0,terrain_turns:b.field.terrainState.duration||0,
    active:b.sides.flatMap(s=>s.active).map(p=>all.indexOf(p)),brought:b.sides.map(s=>s.pokemon.map(p=>all.indexOf(p))),
    mega_used:b.sides.map(s=>+s.pokemon.some(p=>p.species.isMega)),force_switch:b.sides.flatMap(s=>s.active.map(p=>+!!p.switchFlag)),
    winner:b.ended?(b.winner==="p1"?0:b.winner==="p2"?1:2):-1,
    queue:b.queue.list.map(a=>({kind:{move:1,switch:2,megaEvo:3,runSwitch:4,residual:5,instaswitch:6}[a.choice],
      uid:a.pokemon?all.indexOf(a.pokemon):0,slot:a.pokemon?a.pokemon.side.n*2+a.pokemon.position:0,move:a.move?.id?ids.moves[a.move.id]:0,
      target:a.targetLoc||0,switch_target:a.target?+a.target.set.name.slice(1):0,speed:a.speed||0,priority:a.priority||0})),
    mons:all.map(p=>p?{species:ids.species[p.species.id],base_species:ids.species[p.baseSpecies.id],item:ids.items[p.item]||0,
      ability:ids.abilities[p.ability]||0,base_ability:ids.abilities[p.baseAbility]||0,hp:p.hp,max_hp:p.maxhp,
      stats:[p.maxhp,...["atk","def","spa","spd","spe"].map(k=>p.storedStats[k])],types:p.types.map(t=>ids.types[t.toLowerCase()]).concat([0]).slice(0,2),
      stages:stats.map(k=>p.boosts[k]),status:statuses.indexOf(p.status),status_time:p.status==="frz"?p.statusState.time:0,
      pp:p.moveSlots.map(m=>m.pp),max_pp:p.moveSlots.map(m=>m.maxpp),active_turns:p.activeTurns,active_move_actions:p.activeMoveActions,
      stall_counter:p.volatiles.stall?.counter||0,stall_duration:p.volatiles.stall?.duration||0,protect:+!!p.volatiles.protect,flinch:+!!p.volatiles.flinch,
      last_move:p.lastMove?ids.moves[p.lastMove.id]:0,mega_evolved:+!!p.species.isMega}:null)};
 }
 function capture(){const before=[...b.prng.rng.seed],views=e.views();
   const result={views,actors:views.map(actor),state:state(),effects:effects(),cursor:[...b.prng.rng.seed],words:[...words],proof:proof(true),historical:historical?historical.drain():null};
   if(JSON.stringify(before)!==JSON.stringify(b.prng.rng.seed))throw Error("Diagnostic reads consumed battle RNG");
   return result;}
 const initial=capture(),boundaries=[];
 for(let n=0;n<row.cap&&!b.ended;n++){
   const views=e.views(),choices=views.map((v,s)=>{
     if(Sparse.names.includes(row.policy))return Sparse.choose(v,s,row.policy_seed,n,row.policy);
     if(row.policy==='suffix')return Policy.choose(v,s,row.policy_seed,n);
     const r=v.request;if(!r.requires_action)return null;
     const score=pair=>pair.reduce((total,code,slot)=>{const a=r.slots[slot].find(x=>x.code===code);
       if(a.kind!=="move")return total-2;
       const tw=!!v.observation.public.side_conditions.ally.tailwind;
       return total+(a.move_id==="tailwind"?(tw?(row.policy==='interaction'&&n%4===2?20:-10):20):a.move_id==="highhorsepower"?5:a.move_id==="hypervoice"?4:0)+(a.mechanic==="mega"?3:0);
     },0);
     let pairs=r.legal_pairs;
     // A declared mixture: uniform menus on half the boundaries, mechanic
     // coverage preference on the others. No trusted values enter the policy.
     if(["coverage","interaction"].includes(row.policy)&&n%2===0){const best=Math.max(...pairs.map(score));pairs=pairs.filter(p=>score(p)===best);}
     // Policy randomness below is separate from battle RNG.
     const index=((Math.imul(row.policy_seed^n^Math.imul(s+1,2654435761),1664525)+1013904223)>>>0)%pairs.length;
     return {decision_id:r.decision_id,codes:pairs[index]};
   });
   const codes=choices.flatMap((c,s)=>c?c.codes.map((code,slot)=>semantic(views[s].request.slots[slot].find(a=>a.code===code))):Array.from({length:2},()=>({kind:0,slot:0,target:0,mega:0})));
   if(enabled&&views.some(v=>v.request.phase==='move')){semanticDraws=[];counters={7:0,8:0,9:0,10:0};e.__auditResidualCompleted=false;}
   const changes=enabled?Connected.perturb(e,all,row.perturb||'none',n):0;
   const result=e.step(choices);if(!result.accepted)throw Error("Unexpected correction");
   boundaries.push({...capture(),choices:codes,rewards:result.rewards,perturbations:changes});
 }
 const output={id:row.id,preview,entry,initial,boundaries,complete:b.ended};
 if(enabled){historical?.close();Deps.closeDependencies(e);Logs.closeLogging(e);mechanics?.close();}return output;
}
const fd=fs.openSync(process.argv[6],"wx");
try{for(const row of schedule.games)fs.writeSync(fd,JSON.stringify(run(row))+"\n");}finally{fs.closeSync(fd);}
