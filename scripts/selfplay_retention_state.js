"use strict";
// Own simulator state only. The key ledger is a drift guard, not an omission proof.
const contract=require('../config/selfplay/retention_contract.json');
function inspectKeys(value,group){
  for(const key of Object.keys(value))if(!Object.hasOwn(contract.reference_keys[group],key))throw Error('Unclassified reference field '+group+'.'+key);
}
function retentionState(e,all,ids){
  const b=e.battle;inspectKeys(b,'battle');inspectKeys(b.field,'field');
  if(b.eventDepth!==0||b.faintQueue.length)throw Error('Unsupported pending event/faint context');
  const mons=all.map(p=>{
    if(!p)return null;inspectKeys(p,'pokemon');
    if(p.forceSwitchFlag||p.beingCalledBack||p.itemKnockedOff||p.maybeLocked||p.addedType||p.terastallized||p.duringMove)throw Error('Unsupported retained mechanic '+JSON.stringify(Object.fromEntries(['forceSwitchFlag','beingCalledBack','ateBerry','itemKnockedOff','maybeLocked','addedType','terastallized','duringMove'].map(k=>[k,p[k]]))));
    if(p.baseMoveSlots.length!==4||p.moveSlots.length!==4)throw Error('Unsupported move-slot cardinality');
    p.moveSlots.forEach((m,i)=>{
      inspectKeys(m,'move_slot');inspectKeys(p.baseMoveSlots[i],'move_slot');
      if(m!==p.baseMoveSlots[i]|| (m.disabled && !(m.id==='fakeout'&&m.disabledSource==='Fake Out')) || (!m.disabled&&m.disabledSource))throw Error('Unsupported divergent/disabled move slot');
    });
    const statNames=['hp','atk','def','spa','spd','spe'];
    if(p.baseMaxhp!==p.maxhp||statNames.some(k=>p.baseStoredStats[k]!== (k==='hp'?p.maxhp:p.storedStats[k])))throw Error('Unsupported divergent base stats');
    const capability=p.canMegaEvo?ids.species[(''+p.canMegaEvo).toLowerCase().replace(/[^a-z0-9]/g,'')]:0;
    if(capability===undefined)throw Error('Unmapped Mega capability');
    return {position:p.position,base_types:p.baseTypes.map(t=>ids.types[t.toLowerCase()]).concat([0]).slice(0,2),
      base_stats:statNames.map(k=>p.baseStoredStats[k]),base_max_hp:p.baseMaxhp,
      base_pp:p.baseMoveSlots.map(m=>m.pp),base_max_pp:p.baseMoveSlots.map(m=>m.maxpp),mega_capability:capability,ate_berry:!!p.ateBerry};
  });
  const sides=b.sides.map(s=>{inspectKeys(s,'side');return {pokemon_left:s.pokemonLeft,total_fainted:s.totalFainted};});
  return {schema:'native-retention-v1',mons,sides};
}
module.exports={retentionState,inspectKeys};
