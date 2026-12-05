"use strict";
// Only the player's serialized own/public view is accepted, never Battle/PRNG/seed.
const normalize=x=>String(x||'').toLowerCase().replace(/[^a-z0-9]/g,'');
function score(view,policy,slot,a){
 if(a.kind!=='move')return -100;
 const o=view.observation,own=o.own.find(p=>p.active_slot===slot),pub=o.public;
 if(!own)throw Error('Coverage missing active own Pokemon');
 const foes=pub.active.foe.map(id=>pub.creatures[id]).filter(p=>p&&!p.hp.fainted);
 const target=a.target>0?pub.creatures[pub.active.foe[a.target-1]]:null;
 const species=normalize(own.set.species),targetSpecies=normalize(target?.species),move=a.move_id;
 if(a.target<0&&['scald','icebeam','zapcannon','extremespeed','lowkick','fakeout'].includes(move))return -90;
 if(policy==='contact'){
  if(species==='raichu'){
   const par=foes.some(p=>p.status==='par');
   return 1+(move===(par?'fakeout':'zapcannon')?60:0)+(move==='zapcannon'&&targetSpecies==='arcaninehisui'?10:0);
  }
  if(species==='arcaninehisui')return 1+(move===(own.status==='par'?'protect':'extremespeed')?60:0)+(move==='extremespeed'&&targetSpecies==='raichu'?10:0);
 }
 if(species==='milotic'){
  const want=policy==='freeze'?'icebeam':'scald';
  const low=own.hp.hp*5<=own.hp.max_hp*3;
  return 1+(move===want?30:move==='recover'?(low?45:2):move==='protect'?4:0)+(move===want&&targetSpecies==='milotic'?10:0);
 }
 if(species==='garchomp'&&['burn','freeze'].includes(policy))return 1+(move==='protect'?30:move==='powergem'?5:0);
 if(policy==='terrain')return 1+(['lowkick','superpower','fakeout','zapcannon'].includes(move)?10:0);
 return 1+(['scald','recover','protect','lowkick','fakeout'].includes(move)?5:0);
}
function pairs(view,policy){
 if(!['burn','freeze','contact','terrain'].includes(policy))throw Error('Unknown coverage policy');
 const r=view.request;if(r.phase!=='move')return r.legal_pairs;
 const scores=r.legal_pairs.map(pair=>pair.reduce((sum,code,slot)=>{const a=r.slots[slot].find(a=>a.code===code);if(!a)throw Error('Coverage illegal code');return sum+score(view,policy,slot,a);},0));
 const best=Math.max(...scores),result=r.legal_pairs.filter((_,i)=>scores[i]===best);
 if(!result.length)throw Error('Coverage empty legal pair subset');return result;
}
module.exports={pairs,score};
