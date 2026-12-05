"use strict";
// Fixed project coverage defaults. Only this player's serialized own/public DTO.
const Coverage=require('./selfplay_coverage_policy'),Moon=require('./selfplay_moonblast_policy');
const names=['protect-streak','parprotect','deepfreeze','burn-long','moonblast','terrain','hh-direct'];
const id=s=>String(s||'').toLowerCase().replace(/[^a-z0-9]/g,'');
function score(v,policy,slot,a){
 const o=v.observation,own=o.own.find(p=>p.active_slot===slot),pub=o.public;
 if(a.kind!=='move')return -100;
 if(!own)throw Error('Sparse policy missing active own Pokemon');
 const species=id(own.set.species),move=a.move_id,turn=o.turn;
 const target=a.target>0?pub.creatures[pub.active.foe[a.target-1]]:null;
 const ally=o.own.find(p=>p.active_slot!==null&&p.active_slot!==slot&&p.hp.hp>0);
 const pp=(p,m)=>p?.moves.find(x=>x.id===m)?.pp||0;
 if(policy==='hh-direct'){
  if(species==='rillaboom')return move==='highhorsepower'&&a.target>0?100:0;
  if(species==='salamence')return (a.mechanic==='mega'?10:0)+(move===(!pub.side_conditions.ally.tailwind?'tailwind':'hypervoice')?80:0);
  if(species==='milotic')return move==='recover'&&own.hp.hp*5<=own.hp.max_hp*3?100:move==='icebeam'&&a.target>0?50:0;
  return move==='nastyplot'?60:move==='protect'?40:0;
 }
 if(policy==='protect-streak'){
  if(a.mechanic!=='none')return -90;
  if(species==='raichu')return move==='protect'?100:move==='fakeout'&&a.target>0?50:0;
  if(species==='gholdengo')return move===(pp(ally,'protect')?'nastyplot':pp(own,'protect')?'protect':'nastyplot')?100:0;
  return move==='protect'?80:0;
 }
 if(policy==='parprotect'){
  if(species==='milotic'){
   const want=own.status==='par'&&pp(own,'protect')?'protect':'recover';
   return move===want?100:0;
  }
  if(species==='raichu'){
   const mega=a.mechanic==='mega'?15:0;
   if(ally&&id(ally.set.species)==='milotic'&&ally.status!=='par')return mega+(move==='zapcannon'&&a.target===-ally.active_slot-1?100:0);
   return mega+(move==='fakeout'&&a.target>0?100:0);
  }
  return move==='protect'?80:0;
 }
 if(policy==='deepfreeze'||policy==='burn-long'){
  if(a.mechanic!=='none')return -90;
  if(species==='milotic'){
   const low=own.hp.hp*5<=own.hp.max_hp*3;
   const want=own.status==='frz'?'recover':low?'recover':policy==='deepfreeze'?'icebeam':'scald';
   if(a.target<0&&['icebeam','scald'].includes(move))return -90;
   return (move===want?100:0)+(['icebeam','scald'].includes(move)&&id(target?.species)==='milotic'?15:0);
  }
  return move==='nastyplot'?100:move==='protect'?80:0;
 }
 return policy==='moonblast'?Moon.score(v,slot,a):Coverage.score(v,'terrain',slot,a);
}
function choose(v,side,seed,n,policy){
 if(!names.includes(policy))throw Error('Unclassified sparse policy');
 const r=v.request;if(!r.requires_action)return null;let pairs=r.legal_pairs;
 const horizon=policy==='protect-streak'?16:policy==='parprotect'?10:20;
 if(r.phase==='move'&&v.observation.turn<=horizon){
  const scores=pairs.map(pair=>pair.reduce((sum,code,slot)=>sum+score(v,policy,slot,r.slots[slot].find(a=>a.code===code)),0));
  const best=Math.max(...scores);pairs=pairs.filter((_,i)=>scores[i]===best);
 }
 const index=((Math.imul(seed^n^Math.imul(side+1,2654435761),1664525)+1013904223)>>>0)%pairs.length;
 return {decision_id:r.decision_id,codes:pairs[index]};
}
module.exports={names,score,choose};
