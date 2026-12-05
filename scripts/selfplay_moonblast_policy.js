"use strict";
// Complete legal menus and serialized own/public fields only; no private/RNG context.
const normalize=x=>String(x||'').toLowerCase().replace(/[^a-z0-9]/g,'');
function score(view,slot,a){
 if(a.kind!=='move')return -100;
 const o=view.observation,p=o.own.find(p=>p.active_slot===slot);
 if(!p)throw Error('Missing active own Pokemon');
 const foe=a.target>0?o.public.creatures[o.public.active.foe[a.target-1]]:null;
 const species=normalize(p.set.species),target=normalize(foe?.species),move=a.move_id;
 if(a.target<0&&['moonblast','scald'].includes(move))return -90;
 if(species==='primarina')return 1+(move==='moonblast'?60:0)+(move==='moonblast'&&target==='milotic'?10:0);
 if(species==='milotic')return 1+(move==='recover'&&p.hp.hp*5<=p.hp.max_hp*3?55:move==='scald'?35:0)+(move==='scald'&&target==='primarina'?10:0);
 if(['gholdengo','garchomp','raichu'].includes(species))return 1+(move==='protect'?40:0);
 return 1;
}
function pairs(view,policy){
 if(policy!=='moonblast')throw Error('Unknown Moonblast policy');
 const r=view.request;if(r.phase!=='move')return r.legal_pairs;
 const scores=r.legal_pairs.map(pair=>pair.reduce((sum,code,slot)=>{
  const a=r.slots[slot].find(a=>a.code===code);if(!a)throw Error('Illegal menu code');return sum+score(view,slot,a);
 },0));
 const best=Math.max(...scores),result=r.legal_pairs.filter((_,i)=>scores[i]===best);
 if(!result.length)throw Error('Empty Moonblast legal subset');return result;
}
module.exports={pairs,score};
