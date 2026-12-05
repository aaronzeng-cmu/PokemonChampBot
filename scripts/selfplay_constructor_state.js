"use strict";
const {domain:transportDomain}=require('./selfplay_transport_state');
const {hash,stable}=require('./selfplay_omission_state');
const battleFunctions=['toID','trunc','clampIntRange','init','statModify','calculatePP'];
const pokemonFunctions=['getFullDetails','getHealth','getActionSpeed','formeChange','clearVolatile'];
// Keep capture identities outside enumerable/serialized simulator state.
const intrinsicBindings=new WeakMap();
const constants={happiness:255,dynamaxLevel:10,gigantamax:false,showCure:undefined,truantTurn:false,bondTriggered:false,
  heroMessageDisplayed:false,swordBoost:false,shieldBoost:false,syrupTriggered:false,canMegaEvoX:undefined,canMegaEvoY:undefined,
  canUltraBurst:null,canTerastallize:null,volatileStaleness:undefined,pendingStaleness:undefined};
const profiles=['hidden_power','legacy_choices','pruned_objects','combined'];
function domain(e,cohort){
  const b=e.battle,p=b.sides[0].pokemon[0],bodies=o=>keys=>Object.fromEntries(keys.map(k=>{if(typeof o[k]!=='function')throw Error('Constructor intrinsic missing');return [k,o[k].toString()];}));
  return {transport:transportDomain(e,cohort),battle_functions:bodies(b)(battleFunctions),pokemon_functions:bodies(p)(pokemonFunctions)};
}
function loadConstructorDomain(e,cohort,build){
  const fs=require('node:fs'),expected=JSON.parse(fs.readFileSync(build.artifacts['constructor-domain.json'].path,'utf8')),actual=domain(e,cohort);
  if(build.constructor_extension!=='native-constructor-v1'||hash(actual)!==hash(expected)||intrinsicBindings.has(e))throw Error('Unsupported constructor closure');
  intrinsicBindings.set(e,{battle:Object.fromEntries(battleFunctions.map(k=>[k,e.battle[k]])),
    pokemon:new Map(e.battle.sides.flatMap(s=>s.pokemon.map(p=>[p,Object.fromEntries(pokemonFunctions.map(k=>[k,p[k]]))])))});return actual;
}
function guardConstructor(e,d){
  const b=e.battle,bindings=intrinsicBindings.get(e);if(!bindings)throw Error('Unsupported constructor intrinsic capture');
  if(b.gen!==d.transport.control.closure.gen||b.gen<7||b.gameType!=='doubles'||b.activePerHalf!==2||b.ruleTable.has('teratypepreview')||b.teamGenerator!==null||
      b.NOT_FAIL!==''||b.HIT_SUBSTITUTE!==0||b.FAIL!==false||b.SILENT_FAIL!==null||b.field.id!=='')throw Error('Unsupported constructor battle constants');
  for(const k of battleFunctions)if(typeof b[k]!=='function'||b[k]!==bindings.battle[k]||b[k].toString()!==d.battle_functions[k])throw Error('Unsupported constructor battle intrinsic '+k);
  if(b.field.battle!==b||b.queue.battle!==b||b.actions.battle!==b||b.sides.length!==2)throw Error('Unsupported constructor battle topology');
  for(const s of b.sides){
    if(s.battle!==b||s.foe!==b.sides[1-s.n]||s.allySide!==null||s.avatar!==''||s.zMoveUsed!==false||s.dynamaxUsed!==true||s.active.length!==2)throw Error('Unsupported constructor side topology/constants');
    for(const p of s.pokemon){
      if(p.side!==s||p.battle!==b||p.species!==b.dex.species.get(p.species.id)||p.baseSpecies!==b.dex.species.get(p.baseSpecies.id))throw Error('Unsupported constructor Pokemon topology/species definition');
      for(const k of pokemonFunctions)if(typeof p[k]!=='function'||p[k]!==bindings.pokemon.get(p)?.[k]||p[k].toString()!==d.pokemon_functions[k])throw Error('Unsupported constructor Pokemon intrinsic '+k);
      for(const [k,v] of Object.entries(constants))if(p[k]!==v)throw Error('Unsupported constructor Pokemon constant '+k);
      if(stable(p.m)!=='{}'||stable(p.stellarBoostedTypes)!=='[]'||stable(p.ppUps)!=='[3,3,3,3]'||p.canGigantamax!==(b.dex.species.get(p.set.species).canGigantamax||null))throw Error('Unsupported constructor Pokemon data cache');
    }
    for(const p of s.active)if(p&&!s.pokemon.includes(p))throw Error('Unsupported constructor active reference');
  }return true;
}
function constructorState(e,ids){
  const b=e.battle,all=e.rosters.flatMap((rs,s)=>rs.map(r=>b.sides[s].pokemon.find(p=>p.set.name===r.id)||null));
  const stats=['atk','def','spa','spd','spe'],boosts=[...stats,'accuracy','evasion'];
  return {schema:'native-constructor-v1',mons:all.map(p=>p?{
    species:ids.species[p.species.id],base_species:ids.species[p.baseSpecies.id],stats:Object.fromEntries(stats.map(k=>[k,p.storedStats[k]])),
    boosts:boosts.map(k=>p.boosts[k]),ability:ids.abilities[p.ability]||0,base_ability:ids.abilities[p.baseAbility]||0,item:ids.items[p.item]||0,
    status:p.status,types:p.types.map(t=>ids.types[t.toLowerCase()]),apparent_type:p.apparentType,weight_hg:p.weighthg,speed:p.speed,max_hp:p.maxhp,hp:p.hp}:null),
    sides:b.sides.map(s=>({pokemon:s.pokemon.map(p=>all.indexOf(p)),active:s.active.map(p=>p?all.indexOf(p):-1)}))};
}
function perturbConstructor(e,profile,ordinal,original){
  if(!profiles.includes(profile))throw Error('Unknown constructor witness profile');let changed=0;
  const set=(o,k,v)=>{if(stable(o[k])!==stable(v))changed++;o[k]=v;};
  if(profile==='hidden_power'||profile==='combined')for(const s of e.battle.sides)for(const p of s.pokemon){
    set(p,'hpType',ordinal%2?'Fire':'Ice');set(p,'baseHpType',ordinal%2?'Water':'Ghost');set(p,'hpPower',ordinal%2?30:70);set(p,'baseHpPower',ordinal%2?40:60);set(p,'teraType',ordinal%2?'Ice':'Fire');
  }
  if(profile==='legacy_choices'||profile==='combined')for(const s of e.battle.sides){set(s,'lastSelectedMove','struggle');set(s,'lastSelectedMoveSlot',ordinal%4);set(s,'lastEnemySelectedMove','protect');}
  if(profile==='pruned_objects'||profile==='combined')for(const p of original)if(!p.side.pokemon.includes(p)){
    // Never mutate shared p.set / Side.team or the immutable facade roster copies.
    set(p,'hp',ordinal%2?0:1);set(p,'maxhp',997);set(p,'storedStats',{atk:997,def:991,spa:983,spd:977,spe:971});
    set(p,'boosts',{atk:6,def:6,spa:6,spd:6,spe:6,accuracy:6,evasion:6});set(p,'status','frz');set(p,'ability','static');set(p,'item','');
  }return changed;
}
module.exports={domain,loadConstructorDomain,guardConstructor,constructorState,perturbConstructor,profiles,battleFunctions,pokemonFunctions};
if(require.main===module){
  const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
  const cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8')),e=new ReferenceBattle(loadEngine(process.argv[2]),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
  fs.writeFileSync(process.argv[4],JSON.stringify(domain(e,cohort)));
}
