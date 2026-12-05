"use strict";
// Independent legal reference games. Random coupling is a project default;
// mechanics and requests remain the pinned simulator's own implementation.
const Gen5=require("./selfplay_gen5_state");
const {beginStartup,attachChance,guardChance,chanceState,perturbChance,closeChance}=require("./selfplay_chance_state");
const {loadDomain,guardOmissions,perturbOmissions}=require("./selfplay_omission_state");
const {loadControlDomain,guardControl,controlState,perturbControl}=require("./selfplay_control_state");
const {loadTransportDomain,guardTransport,transportState,perturbTransport,attachTransportAudit}=require("./selfplay_transport_state");
const {loadConstructorDomain,guardConstructor,constructorState,perturbConstructor}=require("./selfplay_constructor_state");
const {loadPayloadDomain,payloadState,perturbPayload}=require("./selfplay_payload_state");
const {loadForwardDomain,guardForward,forwardState,installForwardOrdering,installForwardResidual,perturbForward}=require("./selfplay_forward_state");
const {loadQueueDomain,queueState,perturbQueue}=require("./selfplay_queue_state");
const {loadDependencies,guardDependencies,closeDependencies,perturbDependencies}=require("./selfplay_dependencies_state");
const {attachLogging,loggingState,loggingAudit,closeLogging,perturbLogging}=require("./selfplay_logging_state");
const {retentionState}=require("./selfplay_retention_state");
const {callbackMetadata,attachCallbackAudit}=require("./selfplay_callback_state");
const {futureExtension}=require("./selfplay_future_state");
const {project}=require("./selfplay_general_observation");
function actor(view){const a=project(view,dex);a.observation.context=Buffer.from(a.observation.context).toString("base64");return a;}
const fs=require("fs"), {loadEngine,ReferenceBattle}=require("./selfplay_reference_env");
const Sim=loadEngine(process.argv[2]),cohort=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
const dex=JSON.parse(fs.readFileSync(process.argv[4],"utf8")),schedule=JSON.parse(fs.readFileSync(process.argv[5],"utf8"));
const ids=Object.fromEntries(["species","moves","items","abilities","types","natures"].map(k=>[k,Object.fromEntries(dex[k].map(r=>[r.id,r.numeric_id]))]));
const stats=["atk","def","spa","spd","spe","accuracy","evasion"], statuses=["","brn","par","psn","tox","slp","frz","fnt"];
function mix(x){x=(x^(x>>>16))>>>0;x=Math.imul(x,0x7feb352d)>>>0;x=(x^(x>>>15))>>>0;x=Math.imul(x,0x846ca68b)>>>0;return (x^(x>>>16))>>>0;}
function word(seed,turn,channel,occ){return mix(seed^mix(turn^0x9e3779b9)^mix(0x85ebca6b)^mix(0xc2b2ae35)^mix(channel^0x27d4eb2f)^mix(occ^0x165667b1));}
function semantic(a){return {kind:a.kind==="pass"?0:a.kind==="switch"?2:1,slot:a.kind==="switch"?+a.roster_id.slice(1):a.kind==="move"?(a.move_id==="struggle"?4:a.move_slot-1):0,target:a.target||0,mega:+(a.mechanic==="mega")};}
const certificate=JSON.parse(fs.readFileSync(process.argv[7],"utf8"));
const controlBuild=JSON.parse(fs.readFileSync(process.argv[8],"utf8"));
function run(row){
  const continuous=row.chance_mode==='gen5';if(row.chance_mode&&!continuous&&row.chance_mode!=='legacy'||continuous&&row.patches?.length)throw Error('Unsupported stream mode');
  const teams=row.teams.map((n,s)=>row.permutations[s].map(i=>cohort.teams[n].runtime[i]));
  const construction=beginStartup(Sim,process.argv[2]);
  const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams,seed:row.construction_seed||[row.seed,12,13,14],information_mode:row.mode});construction.constructed(e);
  const dependenciesDomain=row.patches?.length?null:loadDependencies(e,cohort,controlBuild);
  function checkedDependencies(mutate=true){if(!dependenciesDomain)return null;guardDependencies(e);const changed=mutate&&row.domain_profile?perturbDependencies(e,row.domain_profile):0;return {state:guardDependencies(e),witness:{profile:row.domain_profile||null,changed}};}
  const queueDomain=row.patches?.length?null:loadQueueDomain(e,cohort,controlBuild);let queueOrdinal=0;
  function checkedQueue(mutate=true){
    if(!queueDomain)return null;queueState(e);
    const changed=mutate&&row.queue_profile?perturbQueue(e,row.queue_profile):0;
    const state=queueState(e);queueOrdinal++;
    return {state,witness:{profile:row.queue_profile||null,changed,ordinal:queueOrdinal}};
  }
  const forwardDomain=row.patches?.length?null:loadForwardDomain(e,cohort,controlBuild);let forwardOrdinal=0;
  function checkedForward(mutate=true){
    if(!forwardDomain)return null;guardForward(e);
    const changed=mutate&&row.forward_profile?perturbForward(e,row.forward_profile):0;
    const state=forwardState(e);forwardOrdinal++;
    return {state,witness:{profile:row.forward_profile||null,changed,ordinal:forwardOrdinal}};
  }
  const payloadDomain=row.patches?.length?null:loadPayloadDomain(e,cohort,controlBuild);let payloadOrdinal=0;
  function checkedPayload(mutate=true){
    if(!payloadDomain)return null;payloadState(e,ids,payloadDomain);
    const changed=mutate&&row.payload_profile?perturbPayload(e,row.payload_profile,payloadOrdinal):0;
    const state=payloadState(e,ids,payloadDomain);payloadOrdinal++;
    return {state,witness:{profile:row.payload_profile||null,changed,ordinal:payloadOrdinal}};
  }
  const constructorDomain=row.patches?.length?null:loadConstructorDomain(e,cohort,controlBuild),original=e.battle.sides.flatMap(s=>[...s.pokemon]);let constructorOrdinal=0;
  function checkedConstructor(mutate=true){
    if(!constructorDomain)return null;guardConstructor(e,constructorDomain);
    const changed=mutate&&row.constructor_profile?perturbConstructor(e,row.constructor_profile,constructorOrdinal,original):0;
    guardConstructor(e,constructorDomain);constructorOrdinal++;
    return {state:constructorState(e,ids),witness:{profile:row.constructor_profile||null,changed,ordinal:constructorOrdinal}};
  }
  const transportDomain=row.patches?.length?null:loadTransportDomain(e,cohort,controlBuild),transportAudit=attachTransportAudit(e);let transportOrdinal=0;
  function checkedTransport(mutate=true){
    if(!transportDomain)return null;guardTransport(e,transportDomain);
    const changed=mutate&&row.transport_profile?perturbTransport(e,row.transport_profile,transportOrdinal):0;
    guardTransport(e,transportDomain);transportOrdinal++;
    return {state:transportState(e),audit:transportAudit.state(),witness:{profile:row.transport_profile||null,changed,ordinal:transportOrdinal}};
  }
  const loggingDomain=row.patches?.length?null:attachLogging(e);let loggingOrdinal=0;
  function checkedLogging(mutate=true){if(!loggingDomain)return null;loggingState(e);const changed=mutate&&row.domain_profile?perturbLogging(e,row.domain_profile,loggingOrdinal):{rejected:0,timestamps:0};loggingOrdinal++;return {state:loggingState(e),audit:loggingAudit(e),witness:{profile:row.domain_profile||null,...changed}};}
  const preview={gen5:Gen5.preview(construction.preview(e),continuous),chance:row.patches?.length?null:{state:{startup:construction.preview(e),semantic:null},witness:{profile:row.chance_profile||null,rejected:0}},dependencies:checkedDependencies(false),logging:checkedLogging(false),queue:checkedQueue(false),forward:checkedForward(false),payload:checkedPayload(false),constructor:checkedConstructor(false),transport:checkedTransport(false),views:e.views(),actors:e.views().map(v=>actor(v))};
  transportAudit.reset();construction.enter(e);
  e.step(e.views().map((v,s)=>({decision_id:v.request.decision_id,order:row.bring.slice(s*4,s*4+4).map(n=>"r"+n)})));
  const startup=construction.finish(e);
  const b=e.battle,all=e.rosters.flatMap((xs,s)=>xs.map(r=>b.sides[s].pokemon.find(p=>p.set.name===r.id)||null));
  // Reference preview prunes omitted Pokemon; retain their original stats in
  // the trusted projection, never reconstruct them from a learner observation.
  const omitted=e.rosters.flatMap(xs=>xs.map(r=>r));
  let channel=7,fieldEvent="",counters={7:0,8:0,9:0,10:0},trace=[];
  if(forwardDomain)installForwardOrdering(e,all,()=>trace,()=>channel,v=>{channel=v;});else {
  const oldSort=b.speedSort,oldField=b.fieldEvent;
  b.fieldEvent=function(event,...args){const old=fieldEvent;fieldEvent=event;try{return oldField.call(this,event,...args);}finally{fieldEvent=old;}};
  b.speedSort=function(...args){
    const old=channel,caller=new Error().stack.split("\n")[2];
    channel=/BattleQueue\.sort/.test(caller)?8:fieldEvent==="Residual"&&/Battle\.fieldEvent/.test(caller)?9:10;
    const before=channel===9?args[0].map(h=>({effect:h.effect?.id,uid:all.indexOf(h.effectHolder),speed:h.speed,order:h.order,subOrder:h.subOrder})):null;
    try{return oldSort.apply(this,args);}finally{if(before)trace.push({kind:'residual-handlers',before});channel=old;}
  };
  }
  if(!continuous)b.prng.rng.next=()=>{const n=counters[channel]++,v=word(row.seed,b.turn,channel,n);trace.push({channel,occurrence:n,word:v,stack:new Error().stack.split("\n").slice(3,7).map(x=>x.trim())});return v;};
  const recordWord=v=>{const n=counters[channel]++;trace.push({channel,occurrence:n,word:v,stack:new Error().stack.split("\n").slice(3,7).map(x=>x.trim())});};
  const chanceAPI=continuous?{guardChance:Gen5.guard,chanceState:Gen5.state,perturbChance:Gen5.perturb,closeChance:Gen5.close}:{guardChance,chanceState,perturbChance,closeChance};
  const chanceDomain=row.patches?.length?null:continuous?Gen5.attachGen5(e,startup,()=>trace,()=>channel,recordWord):attachChance(e,startup,()=>trace,()=>channel);
  const checkedStream=()=>continuous?Gen5.stream(e):{schema:"native-gen5-stream-v1",enabled:false};
  function checkedChance(){if(!chanceDomain)return null;chanceAPI.guardChance(e);const rejected=row.chance_profile?chanceAPI.perturbChance(e,row.chance_profile):0;return {state:chanceAPI.chanceState(e),witness:{profile:row.chance_profile||null,rejected}};}
  for(const patch of row.patches||[]){
    const p=all[patch.uid];if(!p)throw Error('Cannot patch omitted source set');
    p.hp=patch.hp;p.status=statuses[patch.status];p.statusState={id:p.status,target:p,time:patch.status_time,startTime:patch.status_time};
    p.boosts=Object.fromEntries(stats.map((k,i)=>[k,patch.stages[i]]));p.moveSlots.forEach((m,i)=>m.pp=patch.pp[i]);
    p.activeMoveActions=patch.active_move_actions;
    if(patch.stall_counter){p.addVolatile('stall');p.volatiles.stall.counter=patch.stall_counter;p.volatiles.stall.duration=patch.stall_duration;}
    else delete p.volatiles.stall;
  }
  if(row.patches?.length){b.updateSpeed();b.makeRequest('move');counters={7:0,8:0,9:0,10:0};trace=[];}
  function menus(){return e.views().map(v=>{
    const r=v.request;return {phase:r.phase,pairs:(r.legal_pairs||[]).map(pair=>pair.map((code,s)=>semantic(r.slots[s].find(a=>a.code===code))))};
  });}
  function state(){
    const active=b.sides.flatMap(s=>s.active).map(p=>all.indexOf(p));
    const queue=b.queue.list.map(a=>({kind:{move:1,switch:2,megaEvo:3,runSwitch:4,residual:5,instaswitch:6}[a.choice],
      uid:a.pokemon?all.indexOf(a.pokemon):0,slot:a.pokemon?a.pokemon.side.n*2+a.pokemon.position:0,
      move:a.move?.id?ids.moves[a.move.id]:0,target:a.targetLoc||0,
      switch_target:a.target?+a.target.set.name.slice(1):0,speed:a.speed||0,priority:a.priority||0}));
    return {turn:b.turn,phase:b.ended?4:b.requestState==="switch"?(b.queue.list.some(a=>a.choice==="residual")?3:2):1,
      terrain:b.field.terrain==="grassyterrain"?1:0,terrain_turns:b.field.terrainState.duration||0,
      active,brought:b.sides.map(s=>s.pokemon.map(p=>all.indexOf(p))),
      mega_used:b.sides.map(s=>+s.pokemon.some(p=>p.species.isMega)),
      force_switch:b.sides.flatMap(s=>s.active.map(p=>+!!p.switchFlag)),
      draws:counters[7],queue_draws:counters[8],residual_draws:counters[9],queue,
      winner:b.ended?(b.winner==="p1"?0:b.winner==="p2"?1:2):-1,
      mons:all.map((p,i)=>p?{species:ids.species[p.species.id],base_species:ids.species[p.baseSpecies.id],item:ids.items[p.item]||0,ability:ids.abilities[p.ability]||0,base_ability:ids.abilities[p.baseAbility]||0,
        hp:p.hp,max_hp:p.maxhp,stats:[p.maxhp,...["atk","def","spa","spd","spe"].map(k=>p.storedStats[k])],
        types:p.types.map(t=>ids.types[t.toLowerCase()]).concat([0]).slice(0,2),stages:stats.map(k=>p.boosts[k]),status:statuses.indexOf(p.status),
        status_time:p.status==="frz"?p.statusState.time:0,pp:p.moveSlots.map(m=>m.pp),max_pp:p.moveSlots.map(m=>m.maxpp),
        active_turns:p.activeTurns,active_move_actions:p.activeMoveActions,stall_counter:p.volatiles.stall?.counter||0,stall_duration:p.volatiles.stall?.duration||0,
        protect:+!!p.volatiles.protect,flinch:+!!p.volatiles.flinch,last_move:p.lastMove?ids.moves[p.lastMove.id]:0,
        mega_evolved:+!!p.species.isMega}:null)};
  }
  function components(){return e.views().map(v=>({schema:"native-side-components-v1",own:v.observation.own,own_menu:v.observation.own_menu,request:v.request,terminal:v.observation.terminal}));}
  function journals(){return e.views().map(v=>({schema:"native-public-journal-v1",events:v.observation.public.events}));}
  const domain=row.patches?.length?null:loadDomain(e,cohort,certificate);let omissionOrdinal=0;
  function checkedOmissions(){
    if(!domain)return null;guardOmissions(e,all,domain);
    const changed=row.omission_profile?perturbOmissions(e,all,row.omission_profile,omissionOrdinal):0;
    guardOmissions(e,all,domain);omissionOrdinal++;
    return {schema:'history-omission-check-v1',profile:row.omission_profile||null,changed,ordinal:omissionOrdinal};
  }
  const controlDomain=row.patches?.length?null:loadControlDomain(e,cohort,controlBuild);let controlOrdinal=0;
  function checkedControl(){
    if(!controlDomain)return null;guardControl(e,all);
    const changed=row.control_profile?perturbControl(e,all,row.control_profile,controlOrdinal):0;
    const state=controlState(e,all,ids);controlOrdinal++;
    return {state,witness:{profile:row.control_profile||null,changed,ordinal:controlOrdinal}};
  }
  if(forwardDomain)installForwardResidual(e);else attachCallbackAudit(e);
  const initial={gen5:checkedStream(),chance:checkedChance(),dependencies:checkedDependencies(),logging:checkedLogging(),queue:checkedQueue(),forward:checkedForward(),payload:checkedPayload(),constructor:checkedConstructor(),omissions:checkedOmissions(),control:checkedControl(),transport:checkedTransport(),retention:row.patches?.length?null:retentionState(e,all,ids),callbacks:row.patches?.length?null:callbackMetadata(e,all),future:futureExtension(e,all,ids,counters),state:state(),menus:menus(),views:e.views(),actors:e.views().map(v=>actor(v)),components:components(),journals:journals()},boundaries=[];
  for(let n=0;n<row.cap&&!b.ended;n++){
    if(b.requestState==="move"){e.__auditResidualCompleted=false;counters={7:0,8:0,9:0,10:0};trace=[];}
    const before=menus(),views=e.views();
    const choices=views.map((v,s)=>{
      const r=v.request;if(!r.requires_action)return null;
      if(row.scripted?.[n]){
        const pair=row.scripted[n].slice(s*2,s*2+2);
        const codes=r.slots.map((xs,i)=>xs.find(a=>JSON.stringify(semantic(a))===JSON.stringify(pair[i]))?.code);
        if(codes.some(x=>x===undefined))throw Error('Illegal scripted semantic choice');
        return {decision_id:r.decision_id,codes};
      }
      const random=word(row.seed,n,11+s,0)/2**32;
      return {decision_id:r.decision_id,codes:r.legal_pairs[Math.floor(random*r.legal_pairs.length)]};
    });
    const semanticChoices=choices.flatMap((c,s)=>c?c.codes.map((code,slot)=>semantic(views[s].request.slots[slot].find(a=>a.code===code))):[{kind:0,slot:0,target:0,mega:0},{kind:0,slot:0,target:0,mega:0}]);
    if(chanceDomain)chanceAPI.guardChance(e);
    if(dependenciesDomain)guardDependencies(e);
    if(loggingDomain)loggingState(e);
    if(queueDomain)queueState(e);
    if(forwardDomain)guardForward(e);
    const logStart=b.log.length;transportAudit.reset();const result=e.step(choices);
    if(!result.accepted)throw Error("Unexpected reference correction "+JSON.stringify(result.rejection));
    boundaries.push({gen5:checkedStream(),chance:checkedChance(),dependencies:checkedDependencies(),logging:checkedLogging(),queue:checkedQueue(),forward:checkedForward(),payload:checkedPayload(),constructor:checkedConstructor(),omissions:checkedOmissions(),control:checkedControl(),transport:checkedTransport(),retention:row.patches?.length?null:retentionState(e,all,ids),callbacks:row.patches?.length?null:callbackMetadata(e,all),future:futureExtension(e,all,ids,counters),choices:semanticChoices,state:state(),menus:menus(),components:components(),journals:journals(),views:e.views(),actors:e.views().map(v=>actor(v)),rewards:result.rewards,trace:[...trace],log:b.log.slice(logStart)});
  }
  if(chanceDomain)chanceAPI.closeChance(e);
  if(loggingDomain)closeLogging(e);if(dependenciesDomain)closeDependencies(e);
  return {id:row.id,preview,initial,boundaries,complete:b.ended,turn:b.turn,winner:b.winner||null};
}
// Stream complete independent games to avoid V8's single-string size limit.
const output=fs.openSync(process.argv[6],"wx");
try {for(const row of schedule.games)fs.writeSync(output,JSON.stringify(run(row))+"\n");}
finally {fs.closeSync(output);}
