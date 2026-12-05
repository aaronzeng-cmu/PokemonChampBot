"use strict";
const {domain:constructorDomain}=require('./selfplay_constructor_state');
const {hash,stable}=require('./selfplay_omission_state');
const EFFECT_KEYS={species:['id','effectOrder'],ability:['id','target','effectOrder'],item:['id','target','effectOrder'],
 status:['id','target','effectOrder','source','startTime','time'],terrain:['id','effectOrder','source','sourceSlot','duration','target'],
 volatile:['id','name','target','effectOrder','source','sourceSlot','sourceEffect','duration','counter']};
const SLOT_KEYS=['move','id','pp','maxpp','target','disabled','disabledSource','used'];
const profiles=['terrain_holder','source_metadata','faint_history','combined'];
function domain(e,cohort){
  const c=constructorDomain(e,cohort),functions=c.transport.control.closure.functions;
  return {constructor:c,effect_readers:functions.filter(f=>/effectState|sourceEffect|faintedLastTurn|faintedThisTurn/.test(f.body))};
}
function loadPayloadDomain(e,cohort,build){
  const fs=require('node:fs'),actual=domain(e,cohort),expected=JSON.parse(fs.readFileSync(build.artifacts['payload-domain.json'].path,'utf8'));
  if(build.payload_extension!=='native-payload-v1'||hash(actual)!==hash(expected))throw Error('Unsupported payload closure');return actual;
}
function plain(o){return o!==null&&typeof o==='object'&&Object.getPrototypeOf(o)===Object.prototype;}
function keys(o,required,allowed=required){
  if(!plain(o)||required.some(k=>!Object.hasOwn(o,k))||Object.keys(o).some(k=>!allowed.includes(k)))throw Error('Unsupported payload key/type shape');
}
function array(a,n){if(!Array.isArray(a)||a.length!==n||Object.keys(a).length!==n||Object.keys(a).some((k,i)=>k!==String(i)))throw Error('Unsupported payload array shape');}
function effectState(v,kind,e,all,d,owned){
  keys(v,['id','effectOrder'],EFFECT_KEYS[kind]);
  if(owned.has(v))throw Error('Unsupported payload aliased effect state');owned.add(v);
  if(typeof v.id!=='string'||!Number.isInteger(v.effectOrder)||v.effectOrder<0)throw Error('Unsupported payload effect scalar');
  const out={};for(const [k,x] of Object.entries(v)){
    if(kind==='terrain'&&k==='target'){if(x!==e.battle.field)throw Error('Unsupported payload terrain holder');continue;}
    if(k==='target'||k==='source'){
      if(!x||all.indexOf(x)<0)throw Error('Unsupported payload foreign/pruned Pokemon reference');out[k]=all.indexOf(x);
    }else if(k==='sourceEffect'){
      if(!x||x.effectType!=='Move'||!d.constructor.transport.control.closure.ids.moves.includes(x.id))throw Error('Unsupported payload volatile source effect');
      const definition=e.battle.dex.moves.get(x.id);
      for(const name of Object.keys(x))if(typeof x[name]==='function'&&x[name].toString()!==definition[name]?.toString())throw Error('Unsupported payload source callback');
      out[k]=x.id;
    }else{
      if(!['string','number','boolean'].includes(typeof x)||typeof x==='number'&&!Number.isFinite(x))throw Error('Unsupported payload effect value type');
      out[k]=x;
    }
  }return out;
}
function payloadState(e,ids,d){
  const b=e.battle,all=e.rosters.flatMap((rs,s)=>rs.map(r=>b.sides[s].pokemon.find(p=>p.set.name===r.id)||null)),owned=new Set(),slotObjects=new Set(),setObjects=new Set();
  const own=v=>{if(owned.has(v))throw Error('Unsupported payload aliased mutable container');owned.add(v);};
  keys(b.formatData,['id','effectOrder']);keys(b.field.weatherState,['id','effectOrder']);keys(b.field.pseudoWeather,[]);
  if(stable(b.formatData)!==stable({id:b.format.id,effectOrder:0})||b.field.weather!==''||stable(b.field.weatherState)!==stable({id:'',effectOrder:0})||stable(b.field.pseudoWeather)!=='{}')throw Error('Unsupported payload format/weather data');
  for(const v of [b.formatData,b.field.weatherState,b.field.pseudoWeather]){if(owned.has(v))throw Error('Unsupported payload aliased field data');owned.add(v);}
  const slots=p=>{
    array(p.moveSlots,4);array(p.baseMoveSlots,4);own(p.moveSlots);own(p.baseMoveSlots);
    return p.moveSlots.map((m,i)=>{
      keys(m,SLOT_KEYS);if(m!==p.baseMoveSlots[i]||slotObjects.has(m)||typeof m.disabled!=='boolean'||typeof m.disabledSource!=='string'||typeof m.used!=='boolean')throw Error('Unsupported payload move-slot alias/cache');slotObjects.add(m);
      if(typeof m.move!=='string'||typeof m.id!=='string'||typeof m.target!=='string'||!Number.isInteger(m.pp)||!Number.isInteger(m.maxpp)||m.pp<0||m.pp>m.maxpp)throw Error('Unsupported payload move-slot value');
      return Object.fromEntries(['move','id','pp','maxpp','target'].map(k=>[k,m[k]]));
    });
  };
  const teams=b.sides.map(s=>{
    array(s.team,6);own(s.team);keys(s.sideConditions,[]);own(s.sideConditions);array(s.slotConditions,2);own(s.slotConditions);s.slotConditions.forEach(x=>{keys(x,[]);own(x);});
    for(const set of s.team){
      const names=['name','species','item','ability','moves','nature','evs','level','ivs'];keys(set,names,[...names,'gender']);array(set.moves,4);
      if(setObjects.has(set)||['name','species','item','ability','nature'].some(k=>typeof set[k]!=='string')||!Number.isInteger(set.level)||Object.hasOwn(set,'gender')&&!['M','F','N'].includes(set.gender))throw Error('Unsupported payload set scalar/alias');setObjects.add(set);
      for(const name of ['evs','ivs']){keys(set[name],['hp','atk','def','spa','spd','spe']);if(Object.values(set[name]).some(x=>!Number.isInteger(x)))throw Error('Unsupported payload allocation');}
      if(set.moves.some(x=>typeof x!=='string'))throw Error('Unsupported payload set moves');
    }
    for(const p of s.pokemon)if(p.set!==s.team.find(x=>x.name===p.name))throw Error('Unsupported payload source-set reference');
    // Complete actual JSON objects; no set-key whitelist projection.
    return JSON.parse(JSON.stringify(s.team));
  });
  const mons=all.map(p=>{
    if(!p)return null;keys(p.volatiles,[],['protect','stall','flinch']);own(p.volatiles);
    const effects=Object.fromEntries([['species',p.speciesState],['ability',p.abilityState],['item',p.itemState],['status',p.statusState]].map(([k,v])=>[k,effectState(v,k,e,all,d,owned)]));
    effects.volatiles=Object.fromEntries(Object.entries(p.volatiles).map(([id,v])=>[id,effectState(v,'volatile',e,all,d,owned)]));
    return {set:JSON.parse(JSON.stringify(p.set)),move_slots:slots(p),effects};
  });
  return {schema:'native-payload-v1',teams,mons,effect_order:b.effectOrder,
    terrain_id:b.field.terrain,terrain:effectState(b.field.terrainState,'terrain',e,all,d,owned),format_data:JSON.parse(JSON.stringify(b.formatData))};
}
function perturbPayload(e,profile,ordinal){
  if(!profiles.includes(profile))throw Error('Unknown payload witness profile');let changed=0;const b=e.battle;
  if(profile==='terrain_holder'||profile==='combined'){
    if(Object.hasOwn(b.field.terrainState,'target'))delete b.field.terrainState.target;else b.field.terrainState.target=b.field;changed++;
  }
  if(profile==='source_metadata'||profile==='combined')for(const s of b.sides)for(const p of s.pokemon)for(const v of Object.values(p.volatiles))if(v.sourceEffect){
    const move=b.dex.getActiveMove(v.sourceEffect.id);move.diagnosticPayloadOrdinal=ordinal;v.sourceEffect=move;changed++;
  }
  if(profile==='faint_history'||profile==='combined')for(const s of b.sides)for(const k of ['faintedLastTurn','faintedThisTurn']){
    const value=ordinal%2?s.active[0]:null;if(s[k]!==value)changed++;s[k]=value;
  }return changed;
}
module.exports={domain,loadPayloadDomain,payloadState,perturbPayload,profiles};
if(require.main===module){
  const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
  const cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8')),e=new ReferenceBattle(loadEngine(process.argv[2]),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
  fs.writeFileSync(process.argv[4],JSON.stringify(domain(e,cohort)));
}
