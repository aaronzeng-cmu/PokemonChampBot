"use strict";
// Observe original runEvent/singleEvent returns. Never replace a result or word.
function attach(e,all,getWords){
 const b=e.battle,events=[],oldRun=Object.getOwnPropertyDescriptor(b,'runEvent'),oldSingle=Object.getOwnPropertyDescriptor(b,'singleEvent');
 const run=b.runEvent,single=b.singleEvent;let accuracy=null,closed=false,outerSingle=null;
 const uid=p=>{const n=all.indexOf(p);if(n<0)throw Error('Mechanic audit foreign source/target');return n;};
 const base=kind=>({kind,turn:b.turn,position:getWords().length});
 const emit=x=>events.push(x);
 function hh(p,t,acc,forced,word,hit){emit({...base('hh-accuracy'),source:uid(p),target:uid(t),accuracy:forced?null:acc,
  forced,hit,word,source_accuracy_stage:p.boosts.accuracy,target_evasion_stage:t.boosts.evasion,source_ability:p.ability,target_ability:t.ability});}
 Object.defineProperty(b,'runEvent',{enumerable:false,configurable:true,writable:true,value:function(name,target,source,move,...args){
  try {
  const result=run.call(this,name,target,source,move,...args);
  if(name==='Accuracy'&&move?.id==='highhorsepower'){
   if(result===true)hh(source,target,null,true,null,true);
   else{if(!Number.isInteger(result)||result<0)throw Error('Unclassified HH accuracy');accuracy={source,target,accuracy:result,move};}
  }
  if(name==='TryHitSide'&&move?.id==='tailwind'&&result){
   const side=target.side||target;
   if(side.sideConditions.tailwind)emit({...base('tailwind'),action:'restart-failure',side:side.n,source:uid(source),duration:side.sideConditions.tailwind.duration});
  }
  if(name==='TryHit'&&move?.id==='hypervoice'&&source.ability==='aerilate'){
   if(!Array.isArray(target))throw Error('Unexpected Hyper Voice TryHit shape');
   emit({...base('aerilate-try'),source:uid(source),move:move.id,type:move.type,targets:target.map(uid),
    protected:target.map(t=>!!t.volatiles.protect),tailwind:!!source.side.sideConditions.tailwind});
  }
  if(name==='BasePower'&&move?.id==='hypervoice'&&target.ability==='aerilate'){
   emit({...base('aerilate-power'),source:uid(target),target:uid(source),move:move.id,type:move.type,
    marker:move.typeChangerBoosted===b.dex.abilities.get('aerilate'),base_power:args[0],modified_power:result,tailwind:!!target.side.sideConditions.tailwind});
  }
  return result;
  }catch(error){process.stderr.write('Original runEvent/observer error: '+error.stack+'\n');throw error;}
 }});
 Object.defineProperty(b,'singleEvent',{enumerable:false,configurable:true,writable:true,value:function(name,effect,state,target,source,...args){
  try {
  const result=single.call(this,name,effect,state,target,source,...args);
  if(effect?.id==='tailwind'&&name==='SideStart'&&result)emit({...base('tailwind'),action:'start',side:target.n,source:uid(state.source),duration:state.duration});
  if(effect?.id==='tailwind'&&name==='SideEnd')emit({...base('tailwind'),action:'expire',side:target.n,source:uid(state.source),duration:state.duration});
  return result;
  }catch(error){process.stderr.write('Original singleEvent/observer error: '+error.stack+'\n');throw error;}
 }});
 const runHook=b.runEvent,singleHook=b.singleEvent;
 return {
  bindOuter(){if(outerSingle)throw Error('Mechanic observer already bound');outerSingle=b.singleEvent;},
  draw(d){if(d.role!=='accuracy'||b.activeMove?.id!=='highhorsepower')return;
   if(!accuracy||accuracy.move!==b.activeMove||accuracy.target!==b.activeTarget)throw Error('HH draw missing pre-return eligibility');
   if(d.from!==0||d.to!==100)throw Error('HH accuracy range changed');
   hh(accuracy.source,accuracy.target,accuracy.accuracy,false,d.word,d.result<accuracy.accuracy);accuracy=null;
  },
  state(){if(closed||b.runEvent!==runHook||b.singleEvent!==outerSingle)throw Error('Mechanic observer identity changed');return JSON.parse(JSON.stringify(events));},
  close(){if(closed||accuracy||b.singleEvent!==singleHook)throw Error('Mechanic audit unclosed accuracy opportunity/wrapper');
   oldRun?Object.defineProperty(b,'runEvent',oldRun):delete b.runEvent;oldSingle?Object.defineProperty(b,'singleEvent',oldSingle):delete b.singleEvent;closed=true;
  }
 };
}
module.exports={attach};
