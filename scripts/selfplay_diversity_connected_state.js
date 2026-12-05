"use strict";
// New three-team binding of existing independent source inspectors. The old
// two-team certificates remain immutable and are not loaded as acceptance.
const fs=require('fs');
const Control=require('./selfplay_control_state'),Transport=require('./selfplay_transport_state');
const Constructor=require('./selfplay_constructor_state'),Forward=require('./selfplay_forward_state');
const Queue=require('./selfplay_queue_state');
const Omissions=require('./selfplay_diversity_connected_omissions');
const {payloadState}=require('./selfplay_diversity_connected_payload');
const {futureExtension}=require('./selfplay_diversity_connected_future');
const contexts=new WeakMap();
function load(e,cohort,build){
 if(contexts.has(e)||build.diversity_connected_extension!=='three-team-connected-diagnostic-v1')throw Error('Unsupported expanded connected binding');
 const c=Constructor.loadConstructorDomain(e,cohort,build);
 Forward.loadForwardDomain(e,cohort,build);Queue.loadQueueDomain(e,cohort,build);
 contexts.set(e,{constructor:c,original:e.battle.sides.flatMap(s=>s.pokemon),
  omissions:{closure:c.transport.control.closure,sets:e.rosters.flatMap(rs=>rs.map(r=>Omissions.stable(Omissions.signature(r.set))))}});
}
function sideGuard(e,all){
 const b=e.battle,owned=new Set();
 for(const side of b.sides)for(const [id,v] of Object.entries(side.sideConditions)){
  if(id!=='tailwind'||Object.getPrototypeOf(v)!==Object.prototype||owned.has(v)||Reflect.ownKeys(v).sort().join(',')!=='duration,effectOrder,id,source,sourceSlot,target')throw Error('Unsupported connected side payload');
  owned.add(v);
  for(const k of Object.keys(v))if(!('value'in Object.getOwnPropertyDescriptor(v,k)))throw Error('Unsupported connected side accessor');
  if(v.id!==id||v.target!==side||!all.includes(v.source)||v.source.side!==side||!Number.isInteger(v.duration)||v.duration<1||v.duration>4||!Number.isInteger(v.effectOrder)||v.effectOrder<0||v.effectOrder>=b.effectOrder||![side.id+'a',side.id+'b'].includes(v.sourceSlot))throw Error('Unsupported connected side owner/value');
 }
}
function state(e,all,ids,counters){
 const c=contexts.get(e);if(!c)throw Error('Missing expanded source capture');
 sideGuard(e,all);Omissions.guardOmissions(e,all,c.omissions);Constructor.guardConstructor(e,c.constructor);Transport.guardTransport(e,c.constructor.transport);
 return {future:futureExtension(e,all,ids,counters),control:Control.controlState(e,all,ids),transport:Transport.transportState(e),
  payload:payloadState(e,ids,{constructor:c.constructor}),forward:Forward.forwardState(e),queue:Queue.queueState(e)};
}
function perturb(e,all,profile,ordinal){
 const O=require('./selfplay_omission_state'),P=require('./selfplay_payload_state');
 if(profile==='history')return O.perturbOmissions(e,all,'combined',ordinal);
 if(profile==='control')return Control.perturbControl(e,all,'combined',ordinal);
 if(profile==='transport')return Transport.perturbTransport(e,'combined',ordinal);
 if(profile==='constructor')return Constructor.perturbConstructor(e,'combined',ordinal,contexts.get(e).original);
 if(profile==='payload')return P.perturbPayload(e,'combined',ordinal);
 if(profile==='aerilate-history'){
  let changed=0;const b=e.battle,seen=new Set();
  // Preserve retained lastMove.id. Never mutate live queued moves or a Move
  // alias reachable by any pending action. This is an omission witness only.
  const live=new Set(b.queue.list.map(a=>a.move).filter(Boolean));
  for(const move of [b.lastMove,...all.filter(Boolean).flatMap(p=>[p.lastMove,p.lastMoveUsed,p.lastMoveEncore])]){
   if(!move||seen.has(move)||live.has(move))continue;seen.add(move);
   move.typeChangerBoosted=ordinal%2?b.dex.abilities.get('aerilate'):null;changed++;
  }
  return changed;
 }
 if(profile==='none')return 0;
 throw Error('Unknown connected perturbation profile');
}
function guardRejections(e){return Forward.perturbForward(e,'combined')+Queue.perturbQueue(e,'combined');}
function queueMarkerControls(e){
 let count=0;const before=JSON.stringify(Queue.queueState(e));
 for(const a of e.battle.queue.list)if(a.move){
  const descriptor=Object.getOwnPropertyDescriptor(a.move,'typeChangerBoosted');
  Object.defineProperty(a.move,'typeChangerBoosted',{value:{id:'aerilate'},writable:true,configurable:true,enumerable:true});
  try{if(JSON.stringify(Queue.queueState(e))===before)throw Error('Live queue marker disappeared');count++;}
  finally{if(descriptor)Object.defineProperty(a.move,'typeChangerBoosted',descriptor);else delete a.move.typeChangerBoosted;}
  if(JSON.stringify(Queue.queueState(e))!==before)throw Error('Queue marker control failed to restore');
 }
 return count;
}
module.exports={load,state,sideGuard,perturb,guardRejections,queueMarkerControls};
