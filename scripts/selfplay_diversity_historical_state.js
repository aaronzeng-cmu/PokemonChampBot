"use strict";
// Observe original consumers after entry. No alternate PRNG or supplied words.
const {applicationWindow}=require('./selfplay_effects_state');
const identity=p=>p?.side?`${p.side.n}:${p.set?.name}`:p?.pokemon?identity(p.pokemon):p?.effectHolder?identity(p.effectHolder):String(p?.effect?.id||p?.choice||p);
const mon=p=>p?{ident:p.side.id+'abcdef'.charAt(p.position)+': '+p.set.name,hp:p.hp,status:p.status,types:[...p.types],ability:p.ability,boosts:{...p.boosts},stall:p.volatiles.stall?.counter||0}:null;
function attach(e,getTrace){
 const b=e.battle,p=b.prng,c={pending:[],calls:[],hooks:[],moves:new WeakMap(),next:0,ordinal:0,closed:false};
 const fail=m=>{throw Error('Expanded historical observer: '+m);};
 const hook=(key,body)=>{const old=Object.getOwnPropertyDescriptor(p,key),original=p[key];
  const fn=function(...args){if(this!==p)fail('receiver');return body(original,args);};
  Object.defineProperty(p,key,{configurable:true,writable:true,enumerable:false,value:fn});c.hooks.push({key,old,fn});};
 const guard=()=>{if(c.closed)fail('closed');for(const h of c.hooks){const d=Object.getOwnPropertyDescriptor(p,h.key);if(!d||d.value!==h.fn||!d.configurable||!d.writable||d.enumerable)fail('hook identity');}};
 hook('randomChance',(original,args)=>{const call={kind:'chance',numerator:args[0],denominator:args[1]};c.calls.push(call);try{const result=original.apply(p,args);call.returned=result;return result;}finally{c.calls.pop();}});
 hook('sample',(original,args)=>{const call={kind:'sample',before:args[0].map(identity)};c.calls.push(call);try{const result=original.apply(p,args);call.returned=identity(result);return result;}finally{c.calls.pop();}});
 hook('shuffle',(original,args)=>{const call={kind:'shuffle',before:args[0].map(identity),start:args[1]??0,end:args[2]??args[0].length};c.calls.push(call);try{const result=original.apply(p,args);call.after=args[0].map(identity);return result;}finally{c.calls.pop();}});
 function word(value){
  guard();const m=b.activeMove,target=b.activeTarget;if(m&&!c.moves.has(m))c.moves.set(m,c.next++);
  c.pending.push({word:value,ordinal:c.ordinal++,call:c.calls.at(-1)||null,moveRef:m,targetSlot:target?.getSlot(),
   move:m?{id:m.id,group:c.moves.get(m),target:m.target,accuracy:m.accuracy,secondaries:(m.secondaries||[]).map(x=>({chance:x.chance??100}))}:null,
   source:identity(b.activePokemon),target:identity(target),effect:b.effect?.id||null,weather:b.field.weather,status:b.event?.target?.status||null,
   log_position:b.log.length,before:{word:value,source:mon(b.activePokemon),target:mon(target),event_target:mon(b.event?.target?.side?b.event.target:null),will_act:!!b.queue.willAct(),weather:b.field.weather,terrain:b.field.terrain}});
 }
 function drain(){
  guard();if(c.calls.length)fail('unfinished consumer');const trace=getTrace();if(c.pending.length>trace.length)fail('semantic prefix');
  const tail=c.pending.length?trace.slice(-c.pending.length):[];
  const result=c.pending.map((x,i)=>{
   const s=tail[i];if(x.word!==s.word)fail('word ownership');const call=x.call?JSON.parse(JSON.stringify(x.call)):null;
   if(call?.kind==='chance'&&(call.denominator!==s.to-s.from||s.from!==0||call.returned!==(s.result<call.numerator)))fail('chance return');
   if(call?.kind==='sample'&&call.returned!==call.before[s.result])fail('sample return');
   const hit=x.moveRef?.moveHitData?.[x.targetSlot],crit=x.move?.target==='normal'&&hit?!!hit.crit:null;
   if(s.role==='critical'&&x.move?.target==='normal'&&crit!==call?.returned)fail('critical application');
   const next=tail.findIndex((y,j)=>j>i&&y.channel===7),end=next<0?b.log.length:c.pending[next].log_position;
   const {moveRef,before,...data}=x;
   return {...data,call,...s,applied_critical:crit,application:{before,...applicationWindow(b.log,x.log_position,end)}};
  });c.pending=[];return result;
 }
 function close(){guard();if(c.pending.length||c.calls.length)fail('undrained close');for(const h of c.hooks)h.old?Object.defineProperty(p,h.key,h.old):delete p[h.key];c.closed=true;}
 return {word,drain,close,guard};
}
module.exports={attach};
