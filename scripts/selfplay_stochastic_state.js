"use strict";
// Observe original mechanic consumers. No supplied words, state patches or altered returns.
const Gen5=require('./selfplay_gen5_state');
const contexts=new WeakMap();
const fail=m=>{throw Error('Mechanic audit '+m);};
const identity=p=>p?.side?`${p.side.n}:${p.set?.name}`:p?.pokemon?identity(p.pokemon):p?.effectHolder?identity(p.effectHolder):String(p?.effect?.id||p?.choice||p);
function attachGen5(e,startup,getTrace,getChannel,record){
 if(contexts.has(e))fail('duplicate');
 const p=e.battle.prng,c={pending:[],calls:[],old:[],moveIds:new WeakMap(),nextMove:0,ordinal:0};
 const hook=(key,body)=>{const old=Object.getOwnPropertyDescriptor(p,key),original=p[key];c.old.push([key,old]);Object.defineProperty(p,key,{configurable:true,writable:true,value:function(...args){if(this!==p)fail('receiver');return body(original,args);}});};
 hook('randomChance',(original,args)=>{const call={kind:'chance',numerator:args[0],denominator:args[1]};c.calls.push(call);try{const result=original.apply(p,args);call.returned=result;return result;}finally{c.calls.pop();}});
 hook('sample',(original,args)=>{const call={kind:'sample',before:args[0].map(identity)};c.calls.push(call);try{const result=original.apply(p,args);call.returned=identity(result);return result;}finally{c.calls.pop();}});
 hook('shuffle',(original,args)=>{const call={kind:'shuffle',before:args[0].map(identity),start:args[1]??0,end:args[2]??args[0].length};c.calls.push(call);try{const result=original.apply(p,args);call.after=args[0].map(identity);return result;}finally{c.calls.pop();}});
 contexts.set(e,c);
 return Gen5.attachGen5(e,startup,getTrace,getChannel,word=>{
  record(word);const b=e.battle,m=b.activeMove,target=b.activeTarget;
  if(m&&!c.moveIds.has(m))c.moveIds.set(m,c.nextMove++);
  c.pending.push({word,ordinal:c.ordinal++,call:c.calls.at(-1)||null,moveRef:m,targetSlot:target?.getSlot(),
   move:m?{id:m.id,group:c.moveIds.get(m),target:m.target,accuracy:m.accuracy,secondaries:(m.secondaries||[]).map(x=>({chance:x.chance??100}))}:null,
   source:identity(b.activePokemon),target:identity(target),effect:b.effect?.id||null,weather:b.field.weather,
   status:b.event?.target?.status||null,log_position:b.log.length,stack:new Error().stack.split('\n').slice(2,11).map(x=>x.trim())});
 });
}
function drain(e){
 const c=contexts.get(e);if(!c)fail('capture');const semantic=Gen5.state(e).semantic;
 if(c.pending.length>semantic.length)fail('prefix ownership');
 const tail=c.pending.length?semantic.slice(-c.pending.length):[];
 const result=c.pending.map((x,i)=>{
  const s=tail[i];if(x.word!==s.word)fail('word ownership');
  const call=x.call?JSON.parse(JSON.stringify(x.call)):null;
  if(call?.kind==='chance'&&(call.denominator!==s.to-s.from||s.from!==0||call.returned!==(s.result<call.numerator)))fail('chance application');
  if(call?.kind==='sample'&&call.returned!==call.before[s.result])fail('sample application');
  // A single-target original hit packet records applied crit after the draw.
  const hit=x.moveRef?.moveHitData?.[x.targetSlot];
  const appliedCrit=x.move?.target==='normal'&&hit?!!hit.crit:null;
  if(s.role==='critical'&&x.move?.target==='normal'&&appliedCrit!==call?.returned)fail('critical application');
  const {moveRef,...publicData}=x;
  return {...publicData,call,...s,applied_critical:appliedCrit};
 });c.pending=[];return result;
}
function close(e){const c=contexts.get(e);Gen5.close(e);for(const [key,old] of c.old)old?Object.defineProperty(e.battle.prng,key,old):delete e.battle.prng[key];contexts.delete(e);}
module.exports={...Gen5,attachGen5,close,drain};
