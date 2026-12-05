"use strict";
// Trusted turn fixtures, not actor-boundary/full-game admission evidence.
// Legal original rosters/preview first; entry replay and patches are explicit.
const fs=require("fs");
const {loadEngine,ReferenceBattle}=require("./selfplay_reference_env");
const Sim=loadEngine(process.argv[2]);
const cohort=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
const ids=JSON.parse(fs.readFileSync(process.argv[4],"utf8"));
const schedule=JSON.parse(fs.readFileSync(process.argv[5],"utf8"));
const num=kind=>Object.fromEntries(ids[kind].map(r=>[r.id,r.numeric_id]));
const species=num("species"),items=num("items"),abilities=num("abilities"),moves=num("moves"),types=num("types");
const statNames=["atk","def","spa","spd","spe","accuracy","evasion"];
const statusNames=["","brn","par","psn","tox","slp","frz","fnt"];
function mix(x){x=(x^(x>>>16))>>>0;x=Math.imul(x,0x7feb352d)>>>0;x=(x^(x>>>15))>>>0;x=Math.imul(x,0x846ca68b)>>>0;return (x^(x>>>16))>>>0;}
function word(seed,turn,occurrence){return mix(seed^mix(turn^0x9e3779b9)^mix(0x85ebca6b)^mix(0xc2b2ae35)^mix(7^0x27d4eb2f)^mix(occurrence^0x165667b1));}
function run(row){
  const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[11,12,13,14],information_mode:"cts"});
  const b=e.battle,all=b.sides.flatMap(s=>s.pokemon);
  const orders=[row.bring.slice(0,4),row.bring.slice(4)].map(xs=>xs.map(n=>"r"+n));
  e.step(e.views().map((v,n)=>({decision_id:v.request.decision_id,order:orders[n]})));
  // Replay the actual Start callbacks on a fresh diagnostic field. This is
  // deliberately not a second certified legal-preview transition.
  b.field.terrain="";b.field.terrainState={id:""};b.field.weather="";b.field.pseudoWeather={};b.log=[];
  for(const p of all){p.boosts=Object.fromEntries(statNames.map(k=>[k,0]));p.volatiles={};p.activeMoveActions=0;}
  b.updateSpeed();const entry=b.getAllActive();b.speedSort(entry,(a,c)=>c.speed-a.speed);
  for(const p of entry)b.singleEvent("Start",p.getAbility(),p.abilityState,p);
  let draws=0;const drawTrace=[];
  function tape(){draws=0;drawTrace.length=0;b.prng.rng.next=()=>{
    const v=word(row.seed,b.turn,draws++);drawTrace.push({word:v,stack:new Error().stack.split("\n").slice(3,7).map(s=>s.trim())});return v;
  };}
  function state(order=[]){return {turn:b.turn,phase:b.requestState==="switch"?2:1,
    terrain:b.field.terrain==="grassyterrain"?1:0,terrain_turns:b.field.terrainState.duration||0,
    mons:all.map(p=>({species:species[p.species.id],item:items[p.item]||0,ability:abilities[p.ability]||0,
      hp:p.hp,max_hp:p.maxhp,stats:[p.maxhp,...["atk","def","spa","spd","spe"].map(k=>p.storedStats[k])],
      types:p.types.map(t=>types[t.toLowerCase()]).concat([0]).slice(0,2),stages:statNames.map(k=>p.boosts[k]),
      status:statusNames.indexOf(p.status),status_time:p.status==="frz"?p.statusState.time:0,pp:p.moveSlots.map(m=>m.pp),max_pp:p.moveSlots.map(m=>m.maxpp),
      active_turns:p.activeTurns,active_move_actions:p.activeMoveActions,
      stall_counter:p.volatiles.stall?.counter||0,stall_duration:p.volatiles.stall?.duration||0,
      protect:+!!p.volatiles.protect,flinch:+!!p.volatiles.flinch})),
    active:b.sides.flatMap(s=>s.active).map(p=>all.indexOf(p)),action_order:order,draws};}
  for(const patch of row.patches||[]){const p=all[patch.uid];p.hp=patch.hp;p.status=statusNames[patch.status];
    p.statusState={id:p.status,target:p,time:patch.status_time,startTime:patch.status_time};p.boosts=Object.fromEntries(statNames.map((s,n)=>[s,patch.stages[n]]));
    p.moveSlots.forEach((m,n)=>{m.pp=patch.pp[n];});p.activeMoveActions=patch.active_move_actions;
    if(patch.stall_counter){p.addVolatile("stall");p.volatiles.stall.counter=patch.stall_counter;p.volatiles.stall.duration=patch.stall_duration;}
    else delete p.volatiles.stall;
  }
  b.updateSpeed();b.makeRequest("move");
  const initial=state();const results=[];
  for(const choices of row.turns){
    tape();const order=[];const old=b.actions.runMove;
    b.actions.runMove=function(m,p,...args){order.push(b.sides.flatMap(s=>s.active).indexOf(p));return old.call(this,m,p,...args);};
    const commands=[0,1].map(side=>choices.slice(side*2,side*2+2).map(c=>`move ${c.slot+1}${c.target?" "+c.target:""}`).join(", "));
    try{
      for(let s=0;s<2;s++){if(!b.sides[s].choose(commands[s])||!b.sides[s].isChoiceDone())throw Error(`Fixture ${row.id} ${row.label} turn ${b.turn}: `+b.sides[s].choice.error);}
      b.commitChoices();results.push({state:state(order),draw_trace:[...drawTrace],log:[...b.log]});
    }finally{b.actions.runMove=old;}
    if(b.requestState==="switch"||b.ended)break;
  }
  return {id:row.id,initial,results};
}
fs.writeFileSync(process.argv[6],JSON.stringify(schedule.fixtures.map(run))+"\n");
if(schedule.status_probes){
  const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[11,12,13,14],information_mode:"cts"});
  e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:["r0","r1","r2","r3"]})));
  const b=e.battle,s=b.sides[0].active[1],t=b.sides[1].active[0],move=b.dex.getActiveMove("grassyglide");
  const spec=schedule.status_probes,packed=Buffer.alloc(spec.configs.length*spec.samples_per_gate*4);let cursor=0;
  for(const config of spec.configs){for(let seed=0;seed<spec.samples_per_gate;seed++){
    b.log=[];s.status=statusNames[config.status];s.statusState={id:s.status,target:s,time:config.time,startTime:config.time};s.volatiles={};
    let used=0;b.prng.rng.next=()=>word(seed,1,used++);
    const result=b.runEvent("BeforeMove",s,t,move);
    packed[cursor++]=+!!result;packed[cursor++]=statusNames.indexOf(s.status);
    packed[cursor++]=s.status==="frz"?s.statusState.time:0;packed[cursor++]=used;
  }}
  fs.writeFileSync(process.argv[6]+".status.bin",packed);
}
