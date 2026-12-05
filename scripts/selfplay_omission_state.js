"use strict";
// Source-bound arguments in history_omissions.json, plus continuation witnesses.
// These guards close only the listed history/cache omissions for the exact cohort.
const crypto=require('node:crypto');
const id=x=>(''+(x||'')).toLowerCase().replace(/[^a-z0-9]/g,'');
function stable(x){return JSON.stringify(x,(_,v)=>v&&typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]])):v);}
const hash=x=>crypto.createHash('sha256').update(stable(x)).digest('hex');
const stats=['hp','atk','def','spa','spd','spe'];
function signature(s){return {species:id(s.species),item:id(s.item),ability:id(s.ability),nature:id(s.nature),gender:s.gender||'',level:s.level,
  points:stats.map(k=>(s.points||s.evs)[k]),ivs:stats.map(k=>s.ivs[k]),moves:s.moves.map(id)};}
function closure(e,cohort){
  const b=e.battle,d=b.dex,ids={moves:new Set(['struggle']),items:new Set(),abilities:new Set(),species:new Set()},megas={};
  for(const t of cohort.teams)for(const p of t.runtime){ids.species.add(id(p.species));ids.items.add(id(p.item));ids.abilities.add(id(p.ability));p.moves.forEach(m=>ids.moves.add(id(m)));}
  // Champions canMegaEvo uses this exact item mapping. Read all original source
  // sets, including omitted preview Pokemon, so bring-four does not change closure.
  for(const t of cohort.teams)for(const p of t.runtime){const name=d.items.get(p.item).megaStone?.[d.species.get(p.species).name];if(name){const f=d.species.get(name);megas[id(p.species)+':'+id(p.item)]=f.id;ids.species.add(f.id);Object.values(f.abilities).forEach(a=>ids.abilities.add(d.abilities.get(a).id));}}
  const functions=[];
  function add(kind,effect,v){
    function walk(o,path,seen){if(!o||typeof o!=='object'||seen.has(o))return;const next=new Set(seen).add(o);
      for(const [k,x] of Object.entries(o)){if(typeof x==='function')functions.push({kind,effect,path:path+k,body:x.toString()});
        else if(x&&typeof x==='object'&&!['dex','battle'].includes(k))walk(x,path+k+'.',next);}}
    walk(v,'',new Set());
  }
  for(const [kind,values] of Object.entries(ids))for(const value of [...values].sort())add(kind,value,d[kind].get(value));
  for(const value of ['brn','par','frz','flinch','protect','stall','grassyterrain'])add('conditions',value,d.conditions.get(value));
  for(const [value] of b.ruleTable)add('rules',value,d.formats.get(value.replace(/^[+*-]/,'')));
  add('format',b.format.id,b.format);add('scripts','current',d.data.Scripts);
  functions.sort((a,z)=>stable([a.kind,a.effect,a.path]).localeCompare(stable([z.kind,z.effect,z.path])));
  return {gen:b.gen,format_id:cohort.format_id,ids:Object.fromEntries(Object.entries(ids).map(([k,v])=>[k,[...v].sort()])),megas,rules:[...b.ruleTable],functions};
}
function loadDomain(e,cohort,certificate){
  const c=closure(e,cohort);
  if(certificate.schema!=='history-omission-certificate-v1'||certificate.admission!==false||hash(c)!==certificate.closure_sha256)throw Error('Unsupported omission closure');
  const teams=cohort.teams.map(t=>hash(t.runtime.map(signature).map(stable).sort()));
  for(const rs of e.rosters)if(!teams.includes(hash(rs.map(r=>signature(r.set)).map(stable).sort())))throw Error('Unsupported omission source team');
  return {closure:c,sets:e.rosters.flatMap(rs=>rs.map(r=>stable(signature(r.set)))),certificate};
}
function guardOmissions(e,all,domain){
  const b=e.battle,c=domain.closure;
  if(b.gen!==c.gen||b.gen<7||b.format.id!==c.format_id||b.events!==null)throw Error('Unsupported omission event/generation context');
  if(b.field.weather||Object.keys(b.field.pseudoWeather).length||b.sides.some(s=>Object.keys(s.sideConditions).length||s.slotConditions.some(x=>Object.keys(x).length)))throw Error('Unsupported omission field effects');
  if(b.activeMove&&!c.ids.moves.includes(b.activeMove.id))throw Error('Unsupported omission active move');
  for(const p of all){if(!p)continue;
    if(stable(signature(p.set))!==domain.sets[all.indexOf(p)])throw Error('Unsupported omission changed source set');
    const s=p.set,base=id(s.species),mega=c.megas[base+':'+id(s.item)],permitted=[base,mega].filter(Boolean);
    if(!permitted.includes(p.species.id)||!permitted.includes(p.baseSpecies.id)||p.transformed||p.illusion||p.addedType||p.terastallized||!p.knownType)throw Error('Unsupported omission species/type state');
    const expectedAbility=p.species.id===base?id(s.ability):id(p.species.abilities['0']);
    if(p.ability!==expectedAbility||p.baseAbility!==expectedAbility||!c.ids.abilities.includes(p.ability))throw Error('Unsupported omission ability');
    if(p.item!==id(s.item)&&!(p.item===''&&['focussash','sitrusberry'].includes(id(s.item))))throw Error('Unsupported omission item');
    if(!['','brn','par','frz','fnt'].includes(p.status)||Object.keys(p.volatiles).some(k=>!['protect','stall','flinch'].includes(k)))throw Error('Unsupported omission status/lock state');
    if(p.moveSlots.length!==4||p.moveSlots.some((m,i)=>m!==p.baseMoveSlots[i]||m.id!==id(s.moves[i])))throw Error('Unsupported omission move replacement');
    for(const m of p.moveSlots){
      if(m.id!=='fakeout'&&(m.disabled!==false||m.disabledSource!==''))throw Error('Unsupported omission disable handler');
      if(m.id==='fakeout'&&!((m.disabled===false&&m.disabledSource==='')||(m.disabled===true&&m.disabledSource==='Fake Out')))throw Error('Unsupported omission disable representation');
      // Midturn requests contain switches/passes, never a new move choice. The
      // next endTurn clears caches before DisableMove. Ordinary active flags
      // are future-relevant and must have this exact supported normal form.
      if(!b.ended&&b.requestState==='move'&&p.isActive&&p.hp&&m.disabled!==(m.id==='fakeout'&&p.activeMoveActions>0))throw Error('Unsupported omission active disable cache');
    }
  }
  return true;
}
const profiles=['moves','results','boosts','damage','attacked','items','slot_used','bench_disable','combined'];
function perturbOmissions(e,all,profile,ordinal){
  if(!profiles.includes(profile))throw Error('Unknown omission witness profile');
  const groups=profile==='combined'?profiles.slice(0,-1):[profile],b=e.battle;let changes=0;
  const set=(o,k,v)=>{if((o[k]&&typeof o[k]==='object')||(v&&typeof v==='object')||stable(o[k])!==stable(v))changes++;o[k]=v;};
  // Histories containing Pokemon references cannot be JSON-stringified safely.
  const source=all.find(p=>p&&p.isActive)||all.find(Boolean);
  for(const g of groups){
    if(g==='damage')set(b,'lastDamage',ordinal%2?0:193);
    for(const p of all){if(!p)continue;
      if(g==='moves'){set(p,'lastMoveEncore',ordinal%2?null:b.dex.getActiveMove('struggle'));set(p,'lastMoveUsed',ordinal%2?null:b.dex.getActiveMove('protect'));set(p,'lastMoveTargetLoc',ordinal%2?-2:2);set(p,'moveThisTurn',ordinal%2?'':'struggle');}
      if(g==='results'){set(p,'moveThisTurnResult',ordinal%2?false:true);set(p,'moveLastTurnResult',ordinal%2?null:false);}
      if(g==='boosts'){set(p,'statsRaisedThisTurn',!p.statsRaisedThisTurn);set(p,'statsLoweredThisTurn',!p.statsLoweredThisTurn);}
      if(g==='damage'){set(p,'hurtThisTurn',ordinal%2?null:1);set(p,'lastDamage',ordinal%2?0:177);}
      if(g==='attacked'){p.attackedBy=ordinal%2?[]:[{source,damage:0,move:'struggle',thisTurn:true,slot:source.getSlot(),damageValue:0}];changes++;set(p,'timesAttacked',ordinal%2?0:91);}
      if(g==='items'){set(p,'lastItem',ordinal%2?'':'sitrusberry');set(p,'usedItemThisTurn',!p.usedItemThisTurn);}
      if(g==='slot_used')p.moveSlots.forEach(m=>set(m,'used',!m.used));
      if(g==='bench_disable'&&!p.isActive)p.moveSlots.filter(m=>m.id==='fakeout').forEach(m=>{set(m,'disabled',!m.disabled);set(m,'disabledSource',m.disabled?'Fake Out':'');});
    }
  }
  return changes;
}
module.exports={closure,loadDomain,guardOmissions,perturbOmissions,profiles,stable,hash};
if(require.main===module){
  const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
  const Sim=loadEngine(process.argv[2]),cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
  const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
  const value=closure(e,cohort);fs.writeFileSync(process.argv[4],JSON.stringify({closure:value,closure_sha256:hash(value)}));
}
