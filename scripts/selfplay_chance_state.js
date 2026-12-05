"use strict";
// Source-side instrumentation calls the original PRNG implementation unchanged.
const path=require('node:path'),{isProxy}=require('node:util').types;
const {StaticSeal}=require('./selfplay_dependencies_state');
const bindings=new WeakMap(),fail=m=>{throw Error('Unsupported chance '+m);};
const clone=x=>JSON.parse(JSON.stringify(x));
function bounds(from,to){
 if(!Number.isSafeInteger(from)||to!==undefined&&!Number.isSafeInteger(to))fail('nonintegral draw');
 const a=to===undefined?0:from,b=to===undefined?from:to;
 if(a<0||b<=a||b-a>2097152)fail('range');return [a,b];
}
function beginStartup(Sim,engine){
 const {PRNG,Gen5RNG}=require(path.join(engine,'dist/sim/prng'));
 const random=PRNG.prototype.random,next=Gen5RNG.prototype.next,add=Sim.Side.prototype.addPokemon;
 let phase='constructor',uid=-1,active=null,rng=null,draws=[],closed=false;
 Sim.Side.prototype.addPokemon=function(...args){const old=uid;uid=this.n*6+this.pokemon.length;try{return add.apply(this,args);}finally{uid=old;}};
 Gen5RNG.prototype.next=function(){
  if(!active||rng&&this!==rng)fail('unexpected generator');rng=this;
  const before=[...this.seed],word=next.call(this);draws.push({...active,word,before,after:[...this.seed]});return word;
 };
 PRNG.prototype.random=function(from,to){
  const [a,b]=bounds(from,to),stack=new Error().stack,old=active;
  let role;if(phase==='constructor'){if(uid<0||!/Pokemon/.test(stack))fail('constructor reader');role='gender';}
  else if(/BattleQueue\.insertChoice/.test(stack))role='entry-insertion';
  else if(/BattleQueue\.sort/.test(stack))role='team-tie';
  else if(/Field\.setTerrain/.test(stack)&&/Battle\.eachEvent/.test(stack))role='entry-terrain';
  else if(/BattleActions\.runSwitch/.test(stack))role='entry-order';
  else if(/Battle\.eachEvent/.test(stack))role='entry-update';else fail('entry reader '+stack);
  active={phase,role,uid:phase==='constructor'?uid:-1,from:a,to:b};const start=draws.length;
  try{const result=random.call(this,from,to);if(draws.length!==start+1)fail('word cardinality');draws[start].result=result;return result;}finally{active=old;}
 };
 const sideHook=Sim.Side.prototype.addPokemon,randomHook=PRNG.prototype.random,nextHook=Gen5RNG.prototype.next;
 let preview=null,starting=null;
 function state(e){return {schema:'native-startup-chance-v1',starting_seed:e.battle.prng.startingSeed,preview_seed:preview??[...e.battle.prng.rng.seed],entry_seed:phase==='entry'?[...e.battle.prng.rng.seed]:null,draws:clone(draws)};}
 function restore(){if(closed)fail('double close');PRNG.prototype.random=random;Gen5RNG.prototype.next=next;Sim.Side.prototype.addPokemon=add;closed=true;}
 return {
  constructed(e){if(closed||Sim.Side.prototype.addPokemon!==sideHook)fail('constructor hook');Sim.Side.prototype.addPokemon=add;
   if(e.rosters.some(side=>new Set(side.map(p=>p.initial_stats.spe)).size!==6))fail('startup tie multiplicity');},
  preview(e){if(closed||phase!=='constructor')fail('preview phase');return state(e);},
  enter(e){if(closed||phase!=='constructor'||Sim.Side.prototype.addPokemon!==add)fail('entry phase');preview=[...e.battle.prng.rng.seed];starting=e.battle.prng.startingSeed;phase='entry';},
  finish(e){if(PRNG.prototype.random!==randomHook||Gen5RNG.prototype.next!==nextHook||e.battle.prng.startingSeed!==starting)fail('startup implementation');const result=state(e);restore();return result;},
  abort(){if(!closed)restore();}
 };
}
function roleFor(e,channel,stack){
 if(channel===8)return 'queue-tie';if(channel===9)return 'residual-tie';if(channel===10)return 'dispatcher-tie';
 if(channel!==7)fail('channel');
 if(/BattleQueue\.insertChoice/.test(stack))return 'switch-insertion';
 if(/Battle\.randomizer/.test(stack))return 'damage';
 if(/BattleActions\.getDamage|Battle\.getDamage/.test(stack))return 'critical';
 if(/BattleActions\.hitStepAccuracy/.test(stack))return 'accuracy';
 if(/BattleActions\.selfDrops/.test(stack))return 'self-drop';
 if(/BattleActions\.secondaries/.test(stack))return 'secondary';
 if(/PRNG\.sample/.test(stack))return 'target';
 const id=e.battle.effect?.id;if(id==='par')return 'paralysis';if(id==='frz')return 'thaw';if(id==='stall')return 'protect';if(id==='static')return 'static';
 fail('unclassified semantic site '+id+' '+stack);
}
function attachChance(e,startup,getTrace,getChannel){
 if(bindings.has(e))fail('capture');const b=e.battle,p=b.prng,r=p.rng,old=Object.getOwnPropertyDescriptor(p,'random'),random=p.random;
 let sourceTrace=getTrace(),semantic=[];
 const sync=()=>{const xs=getTrace();if(xs!==sourceTrace){sourceTrace=xs;semantic=[];}};
 Object.defineProperty(p,'random',{configurable:true,writable:true,enumerable:false,value:function(from,to){
  if(this!==p)fail('foreign random receiver');
  guardChance(e);sync();const [a,z]=bounds(from,to),channel=getChannel(),role=roleFor(e,channel,new Error().stack),before=sourceTrace.length;
  const result=random.call(this,from,to);const words=sourceTrace.slice(before).filter(t=>t.channel!==undefined);
  if(this!==p||words.length!==1||words[0].channel!==channel)fail('semantic word ownership');
  const {occurrence,word}=words[0];semantic.push({channel,occurrence,word,role,from:a,to:z,result});return result;
 }});
 const c={b,p,r,startup:clone(startup),seed:[...r.seed],descriptors:['prng','prngSeed'].map(k=>[k,Object.getOwnPropertyDescriptor(b,k)]),seal:new StaticSeal([['prng',p]]),sync,getTrace,getSemantic:()=>semantic,restore:()=>old?Object.defineProperty(p,'random',old):delete p.random};
 bindings.set(e,c);guardChance(e);return c;
}
function guardChance(e){const c=bindings.get(e);if(!c||e.battle!==c.b)fail('battle owner');
 for(const [k,old] of c.descriptors){const d=Object.getOwnPropertyDescriptor(c.b,k);if(!d||!('value'in d)||d.value!==old.value||d.writable!==old.writable||d.configurable!==old.configurable||d.enumerable!==old.enumerable)fail('battle descriptor');}
 if(isProxy(c.p)||isProxy(c.r))fail('generator proxy');c.seal.check();
 if(c.b.prng!==c.p||c.p.rng!==c.r)fail('generator owner');
 if(c.b.prngSeed!==c.startup.starting_seed||c.p.startingSeed!==c.startup.starting_seed||c.r.seed.some((v,i)=>v!==c.seed[i]))fail('seed state');return c;
}
function chanceState(e){const c=guardChance(e);c.sync();const words=c.getTrace().filter(t=>t.channel!==undefined);if(words.length!==c.getSemantic().length)fail('missing semantic word');
 return {startup:clone(c.startup),semantic:clone(c.getSemantic())};
}
function perturbChance(e,profile){if(!['owners','seed','methods','combined'].includes(profile))fail('profile');const c=guardChance(e);let rejected=0;
 const property=(o,k,value)=>{const old=Object.getOwnPropertyDescriptor(o,k);Object.defineProperty(o,k,{value,writable:true,configurable:true,enumerable:old?.enumerable??true});try{let caught=false;try{guardChance(e);}catch(x){if(!/^Unsupported (chance|dependencies) /.test(x.message))throw x;caught=true;}if(!caught)throw Error('Chance witness accepted');rejected++;}finally{old?Object.defineProperty(o,k,old):delete o[k];}guardChance(e);};
 if(profile==='owners'||profile==='combined'){property(c.b,'prng',Object.assign(Object.create(Object.getPrototypeOf(c.p)),c.p));property(c.p,'rng',new Proxy(c.r,{}));}
 if(profile==='seed'||profile==='combined'){property(c.b,'prngSeed','0,0,0,0');property(c.p,'startingSeed','0,0,0,0');property(c.r.seed,'0',c.r.seed[0]^1);property(c.r,'seed',[...c.r.seed]);}
 if(profile==='methods'||profile==='combined'){property(c.r,'next',new Proxy(c.r.next,{}));property(c.p,'random',new Proxy(c.p.random,{}));}return rejected;
}
function closeChance(e){const c=guardChance(e);c.restore();bindings.delete(e);}
module.exports={beginStartup,attachChance,guardChance,chanceState,perturbChance,closeChance,bounds,roleFor};
