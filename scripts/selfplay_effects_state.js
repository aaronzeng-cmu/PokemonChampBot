"use strict";
// Read-only context at the original word; original mechanic methods are not patched.
const Base=require('./selfplay_stochastic_state'),contexts=new WeakMap();
// These protocol records begin another action or finish the current step.
// The closed two-team domain has no called/nested moves. A later deterministic
// action (notably Parting Shot) need not consume another channel-7 word.
const applicationBoundaries=new Set(['move','switch','drag','replace','upkeep','turn','win','tie']);
function applicationWindow(log,start,rawEnd){
 if(!Array.isArray(log)||!Number.isSafeInteger(start)||!Number.isSafeInteger(rawEnd)||start<0||start>rawEnd||rawEnd>log.length)throw Error('Applied observer log bounds');
 let end=rawEnd,stop=null;
 for(let i=start;i<rawEnd;i++){
  if(typeof log[i]!=='string')throw Error('Applied observer protocol line');
  const tag=log[i].split('|',3)[1];
  if(applicationBoundaries.has(tag)){end=i;stop=tag;break;}
 }
 return {lines:log.slice(start,end),raw_lines:log.slice(start,rawEnd),
  scope:{schema:'action-delimited-application-v1',start,end,raw_end:rawEnd,stop}};
}
function mon(p){return p?{ident:p.side.id+'abcdef'.charAt(p.position)+': '+p.set.name,hp:p.hp,status:p.status,types:[...p.types],ability:p.ability,boosts:{...p.boosts},stall:p.volatiles.stall?.counter||0}:null;}
function attachGen5(e,startup,getTrace,getChannel,record){
 const c={pending:[]};contexts.set(e,c);
 return Base.attachGen5(e,startup,getTrace,getChannel,word=>{
  record(word);const b=e.battle;c.pending.push({word,source:mon(b.activePokemon),target:mon(b.activeTarget),event_target:mon(b.event?.target?.side?b.event.target:null),will_act:!!b.queue.willAct(),weather:b.field.weather,terrain:b.field.terrain});
 });
}
function drain(e){
 const c=contexts.get(e),events=Base.drain(e);
 if(events.length!==c.pending.length)throw Error('Applied observer cardinality');
 const result=events.map((event,i)=>{
  if(event.word!==c.pending[i].word)throw Error('Applied observer word');
  const next=events.slice(i+1).find(x=>x.channel===7);
  const end=next?next.log_position:e.battle.log.length;
  return {...event,application:{before:c.pending[i],...applicationWindow(e.battle.log,event.log_position,end)}};
 });c.pending=[];return result;
}
function close(e){Base.close(e);contexts.delete(e);}
module.exports={...Base,attachGen5,drain,close,applicationWindow};
