"use strict";
// Trusted differential adapter. Actor tensors derive ONLY from P2 ActorViews;
// raw canonical engine state is a separate control-plane result.
const readline = require("readline"), fs = require("fs");
const {ReferenceBattle,loadEngine}=require("./selfplay_reference_env");
const Sim=loadEngine(process.argv[2]), dex=JSON.parse(fs.readFileSync(process.argv[3],"utf8")), envs=new Map();
const norm=s=>(s||"").toLowerCase().replace(/[^a-z0-9]/g,"");
const speciesID=s=>dex.species.find(p=>p.id===norm(s)).numeric_id;
function chance(seed,turn,uid,tag) {
  let x=(seed ^ Math.imul(turn,0x9e3779b9) ^ Math.imul(uid,0x85ebca6b) ^ Math.imul(tag,0xc2b2ae35))>>>0;
  x^=x>>>16;x=Math.imul(x,0x7feb352d);x^=x>>>15;x=Math.imul(x,0x846ca68b);return (x^(x>>>16))>>>0;
}
function controls(e, seed) {
  const b=e.battle,uid=p=>p.side.n*6+Number(p.set.name.slice(1));
  b.speedSort=function(list,comparator=this.comparePriority) {
    const key=x=>x.pokemon?.side ? uid(x.pokemon) : x.target?.side ? uid(x.target) : null;
    list.sort((a,c)=>comparator(a,c) || (key(a)===null||key(c)===null?0:chance(seed,this.turn,key(a),1)-chance(seed,this.turn,key(c),1)||key(a)-key(c)));
  };
  const original=b.randomChance;
  b.randomChance=function(n,d) {
    if (this.effect?.id==="stall") {
      const p=this.effectState.target;
      return Math.floor(chance(seed,this.turn,uid(p),2)*d/2**32)<n;
    }
    return original.call(this,n,d);
  };
  // In admitted doubles, retargeting a fainted foe leaves at most one living
  // alternative. The native domain has no random-target moves.
}
const ref=s=>{
  const match=/^(ally|foe)([01])?:(r|seen)([0-5])$/.exec(s||"");
  return match ? [Number(match[1]==="foe"),Number(match[4])] : [-1,-1];
};
function health(token) {if(!token||token.includes("fnt"))return [0,0];return token.split(" ")[0].split("/").map(n=>parseInt(n,10));}
function events(view) {
  const result=[];
  for (const e of view.observation.public.events) {
    const f=e.fields,[side,id]=ref(f[0]),[ts,tr]=ref(f[2]);let row=null;
    if (["switch","drag"].includes(e.type)) {
      const slot=Number(/^(ally|foe)([01]):/.exec(f[0])[2]);
      result.push([1,side,id,-1,-1,slot,speciesID(f[1].split(",")[0])]);
      const [hp,max]=health(f[2]);result.push([12,side,id,-1,-1,hp,max]);continue;
    }
    if(e.type==="move")row=[2,side,id,ts,tr,Number(norm(f[1])==="protect"),0];
    if(e.type==="-damage") {const [hp,max]=health(f[1]);row=[3,side,id,-1,-1,hp,max];}
    if(e.type==="faint")row=[4,side,id,-1,-1,0,0];
    if(e.type==="-singleturn"&&norm(f[1])==="protect")row=[5,side,id,-1,-1,0,0];
    if(e.type==="-fail")row=[6,side,id,-1,-1,0,0];
    if(e.type==="-activate"&&norm(f[1])==="moveprotect")row=[7,side,id,-1,-1,0,0];
    if(e.type==="turn")row=[8,-1,-1,-1,-1,Number(f[0]),0];
    if(e.type==="upkeep")row=[9,-1,-1,-1,-1,0,0];
    if(e.type==="win")row=[10,-1,-1,-1,-1,f[0]==="ally"?view.side:1-view.side,0];
    if(e.type==="-notarget")row=[11,side,id,-1,-1,0,0];
    if(row)result.push(row);
  }return result;
}
function compact(e,side) {
  const v=e.view(side),o=v.observation,k=o.public,r=v.request;
  const own=o.own.map(p=>[speciesID(p.set.species),p.hp.hp,p.hp.max_hp,
    p.moves.find(m=>m.id==="nightshade").pp,p.moves.find(m=>m.id==="protect").pp,
    p.brought===null?-1:Number(p.brought),p.active_slot===null?-1:p.active_slot,p.stats.spe]);
  const foe=Array.from({length:6},()=>Array(7).fill(-1));
  for(const [key,p] of Object.entries(k.creatures).filter(([_,p])=>p.side==="foe")) {
    const index=Number(p.id.slice(4)),hp=p.hp,slot=k.active.foe.indexOf(key);
    foe[index]=[speciesID(p.species),Math.round(hp.fraction*100),Math.round(hp.fraction_interval[0]*100),
      Math.round(hp.fraction_interval[1]*100),Number(hp.fainted),Number(p.moves.includes("nightshade"))+2*Number(p.moves.includes("protect")),slot];
  }
  return {schema:"compact-doubles-v1",phase:r.phase,revision:Number(r.decision_id),pairs:r.legal_pairs||[],
    observation:{own,foe,preview:[0,1,2,3,4,5],sheet:o.open_team_sheet?dex.species.map(p=>[p.numeric_id,p.numeric_id,0,0,50]):Array.from({length:6},()=>Array(5).fill(-1)),
      field:[o.turn,Number(o.information_mode==="ots"),o.terminal?(o.terminal.outcome==="win"?1:o.terminal.outcome==="loss"?-1:0):0],events:events({...v,side})}};
}
function core(e) {
  const b=e.battle,mons=[],active=[],order=[],seen_map=Array(12).fill(99),seen_count=[0,0],pub=Array.from({length:12},()=>Array(5).fill(-1));
  for(let side=0;side<2;side++) {
    const s=b.sides[side],k=e.knowledge[1-side],all=e.rosters[side];
    for(let r=0;r<6;r++) {
      const p=s.pokemon.find(p=>p.set.name===`r${r}`),set=all[r].set,sp=speciesID(set.species);
      const stall=p?.volatiles.stall;
      mons.push([sp,p?p.hp:all[r].initial_hp,all[r].initial_hp,all[r].initial_stats.spe,
        p?p.moveSlots.find(m=>m.id==="nightshade").pp:dex.moves[0].reference_pp,p?p.moveSlots.find(m=>m.id==="protect").pp:dex.moves[1].reference_pp,
        stall?.counter||0,stall?b.turn+Number(b.requestState==="switch")+Math.max(0,stall.duration-1):0,Number(e.previewDone&&!!p)]);
      const alias=k.aliases[`foe:r${r}`];if(alias) {
        const index=Number(alias.slice(4)),m=k.creatures[`foe:${alias}`],hp=m.hp;
        seen_map[side*6+r]=index;seen_count[side]++;
        pub[side*6+index]=[sp,Math.round(hp.fraction*100),Math.round(hp.fraction_interval[1]*100),Number(hp.fainted),Number(m.moves.includes("nightshade"))+2*Number(m.moves.includes("protect"))];
      }
    }
    active.push(...[0,1].map(i=>s.active[i]?Number(s.active[i].set.name.slice(1)):99));
    const selected=s.pokemon.map(p=>Number(p.set.name.slice(1)));
    order.push(...selected,...[0,1,2,3,4,5].filter(r=>!selected.includes(r)));
  }
  return {turn:b.turn,revision:e.revisions[0],phase:b.ended?3:!e.previewDone?0:b.requestState==="switch"?2:1,
    winner:!b.winner?99:b.winner==="p1"?0:1,mode:Number(e.mode==="ots"),mons,active,order,seen_map,seen_count,public:pub,
    protect:[0,1].flatMap(side=>Array.from({length:6},(_,r)=>Number(!!b.sides[side].pokemon.find(p=>p.set.name===`r${r}`)?.volatiles.protect))),
    boundaries:e.counts.boundaries,completed_turns:e.counts.completed_turns,decisions:e.counts.actor_decisions,
    queue:b.queue.list.map(a=>({choice:a.choice,pokemon:a.pokemon?.set.name||null}))};
}
function result(e,op) {return {views:[compact(e,0),compact(e,1)],...(op.audit===false?{}:{core:core(e)})};}
function run(op) {
  if(op.op==="chance")return op.inputs.map(x=>chance(...x));
  if(op.op==="reset") {const e=new ReferenceBattle(Sim,op.config);e.chanceSeed=op.chance_seed;controls(e,op.chance_seed);envs.set(op.id,e);return result(e,op);}
  const e=envs.get(op.id);if(!e)throw Error("Unknown environment");
  if(op.op==="step") {const step=e.step(op.choices);if(!step.accepted)throw Error("Unexpected reference rejection");return {...result(e,op),rewards:step.rewards,completed_turns:step.completed_turns};}
  if(op.op==="snapshot_trusted")return {state:e.snapshot(),chance_seed:e.chanceSeed};
  if(op.op==="restore_trusted") {e.restore(op.snapshot.state);e.chanceSeed=op.snapshot.chance_seed;controls(e,e.chanceSeed);return result(e,op);}
  if(op.op==="view")return result(e,op);
  if(op.op==="close") {envs.delete(op.id);return {};}
  throw Error("Unsupported oracle operation");
}
if(require.main===module) {
  readline.createInterface({input:process.stdin}).on("line",line=>{
    try {const msg=JSON.parse(line);if(!Array.isArray(msg.operations)||msg.operations.length>64)throw Error("Batch limit");
      process.stdout.write(JSON.stringify({results:msg.operations.map(op=>{try{return {ok:true,result:run(op)};}catch(err){return {ok:false,error:err.stack};}})})+"\n");
    }catch(err){process.stdout.write(JSON.stringify({error:err.message})+"\n");}
  });
}
