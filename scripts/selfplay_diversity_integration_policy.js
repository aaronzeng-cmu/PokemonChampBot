"use strict";
// Project coverage defaults. Only the submitting player's public/own DTO is read.
const id=s=>String(s||'').toLowerCase().replace(/[^a-z0-9]/g,'');
function preference(v,side,pair){
 const r=v.request,o=v.observation,p=o.public,own=o.own;
 const salamence=own.find(x=>id(x.set.species)==='salamence'&&x.active_slot!==null&&x.hp.hp>0);
 const tw=!!p.side_conditions.ally.tailwind,turn=o.turn;
 const active=p.active.foe.map(k=>p.creatures[k]);
 return pair.reduce((sum,code,slot)=>{
  const a=r.slots[slot].find(x=>x.code===code),user=own.find(x=>x.active_slot===slot),move=a.move_id;
  if(r.phase!=='move')return sum+(a.kind==='switch'&&id(own.find(x=>x.roster_id===a.roster_id)?.set.species)==='raichu'?12:0);
  if(a.kind==='switch')return sum+(side===1&&id(user?.set.species)==='raichu'&&turn>=2&&id(own.find(x=>x.roster_id===a.roster_id)?.set.species)==='incineroar'?40:-15);
  if(a.kind!=='move')return sum;
  const species=id(user?.set.species);
  let score=a.mechanic==='mega'?(species==='salamence'?20:-10):0;
  if(species==='salamence'){
   if(side===0)score+=turn===1?(move==='protect'?35:0):(move==='hypervoice'?35:0);
   else score+=!tw?(move==='tailwind'?35:0):(move==='protect'?30:0);
  }else if(species==='raichu'){
   if(side===0&&salamence&&salamence.status!=='par'&&turn>=2)score+=move==='zapcannon'&&a.target===-salamence.active_slot-1?40:0;
   else score+=move==='protect'&&turn<3?30:move==='focusblast'&&a.target>0?8:0;
  }else if(species==='incineroar')score+=move==='partingshot'&&a.target>0?25:0;
  else score+=move==='highhorsepower'&&a.target>0?12:move==='protect'&&turn<3?8:0;
  // Prefer foe targets for ordinary attacks; ally Zap Cannon above is deliberate.
  if(a.target>0&&active[a.target-1]?.hp?.fainted===false)score+=1;
  return sum+score;
 },0);
}
function choose(v,side,policySeed,n){
 const r=v.request;if(!r.requires_action)return null;
 let pairs=r.legal_pairs;
 // The first eight public turns set up interactions; the uniform tail guarantees
 // this is a finite coverage prefix, not an endless Protect/Parting Shot script.
 if(v.observation.turn<=8){const best=Math.max(...pairs.map(p=>preference(v,side,p)));pairs=pairs.filter(p=>preference(v,side,p)===best);}
 const index=((Math.imul(policySeed^n^Math.imul(side+1,2654435761),1664525)+1013904223)>>>0)%pairs.length;
 return {decision_id:r.decision_id,codes:pairs[index]};
}
module.exports={choose,preference};
