"use strict";
// The only input is the player's serialized own/public view, including public turn.
const normalize=x=>String(x||'').toLowerCase().replace(/[^a-z0-9]/g,'');
function score(view,slot,a){
 if(a.kind!=='move')return -100;
 if(a.mechanic!=='none')return -90;
 const own=view.observation.own.find(p=>p.active_slot===slot);
 if(!own)throw Error('Rare Protect missing own active');
 const move=a.move_id,species=normalize(own.set.species);
 if(view.observation.turn<=8){
  if(species==='raichu'&&move==='protect')return 100;
  if(['nastyplot','calmmind'].includes(move))return 100;
 }
 if(a.target<0&&['zapcannon','fakeout','focusblast','shadowball','moonblast','flareblitz','darkestlariat','dragonpulse','earthpower','powergem','scald','icebeam','extremespeed','headsmash','lowkick','superpower','woodhammer','grassyglide'].includes(move))return -80;
 return ['makeitrain','shadowball','hypervoice','moonblast','zapcannon','focusblast','flareblitz','darkestlariat','dragonpulse','earthpower','powergem','scald','icebeam','extremespeed','headsmash','lowkick','superpower','woodhammer','grassyglide','struggle'].includes(move)?20:1;
}
function pairs(view,policy){
 if(policy!=='rareprotect')throw Error('Unknown rare Protect policy');
 const r=view.request;if(r.phase!=='move')return r.legal_pairs;
 const scores=r.legal_pairs.map(pair=>pair.reduce((sum,code,slot)=>{
  const a=r.slots[slot].find(a=>a.code===code);if(!a)throw Error('Rare Protect illegal code');return sum+score(view,slot,a);
 },0));
 const best=Math.max(...scores),result=r.legal_pairs.filter((_,i)=>scores[i]===best);
 if(!result.length)throw Error('Rare Protect empty legal pairs');return result;
}
module.exports={pairs,score};
