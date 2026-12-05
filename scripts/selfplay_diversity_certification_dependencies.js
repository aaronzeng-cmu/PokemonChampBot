"use strict";
// Three-team selected static closure. Guards preserve original pinned methods.
// Derived from the immutable two-team guard; Tailwind condition and 18 sheets are explicit additions.
// This runtime guard is evidence, not a complete connected omission/admission argument.
const {domain:queueDomain}=require('./selfplay_queue_state');
const {hash,stable}=require('./selfplay_omission_state');
const {isProxy,isMap,isSet}=require('node:util').types;
const bindings=new WeakMap();
const id=x=>String(x||'').toLowerCase().replace(/[^a-z0-9]/g,'');
const fail=m=>{throw Error('Unsupported dependencies '+m);};
const sym=k=>{if(typeof k==='string')return k;const global=Symbol.keyFor(k);if(global)return '@@global:'+global;
 const name=Object.getOwnPropertyNames(Symbol).find(n=>Symbol[n]===k);return name?'@@'+name:fail('symbol');};
const keys=o=>Reflect.ownKeys(o).map(k=>[sym(k),k]).sort(([a],[b])=>a.localeCompare(b));
const equal=(a,b)=>Object.is(a,b);

// Every descriptor, primitive, Map entry, graph edge, prototype and function
// identity in the selected static graph participates. Accessors are not invoked.
class StaticSeal {
 constructor(roots,external=new Map()){
  this.nodes=[];this.ids=new Map();this.external=external;
  const value=v=>{
   if(v===undefined)return {t:'undefined'};if(v===null)return {t:'null'};
   if(['string','boolean'].includes(typeof v))return {t:typeof v,v};
   if(typeof v==='number')return {t:'number',v:Object.is(v,-0)?'-0':String(v)};
   if(!['object','function'].includes(typeof v)||isProxy(v))fail('static value/proxy');
   if(external.has(v))return {t:'external',v:external.get(v)};
   if(this.ids.has(v))return {t:'ref',v:this.ids.get(v)};
   const n=this.nodes.length;this.ids.set(v,n);const row={object:v,proto:Object.getPrototypeOf(v),descriptors:Object.getOwnPropertyDescriptors(v)};
   this.nodes.push(row);row.entries=isMap(v)?[...v]:isSet(v)?[...v].map(x=>[x]):null;
   row.snapshot={kind:typeof v==='function'?'function':isMap(v)?'Map':isSet(v)?'Set':Array.isArray(v)?'Array':'Object',
    ...(typeof v==='function'?{body:v.toString()}:{}),proto:value(row.proto),props:keys(v).map(([name,k])=>{
     const d=row.descriptors[k];return [name,{e:d.enumerable,c:d.configurable,...('value'in d?{w:d.writable,value:value(d.value)}:{get:value(d.get),set:value(d.set)})}];}),
    ...(row.entries?{entries:row.entries.map(xs=>xs.map(value))}:{})};
   return {t:'ref',v:n};
  };
  this.snapshot={roots:roots.map(([k,v])=>[k,value(v)]),nodes:this.nodes.map(r=>r.snapshot)};this.digest=hash(this.snapshot);
 }
 check(){for(const row of this.nodes){const o=row.object;
  if(isProxy(o)||Object.getPrototypeOf(o)!==row.proto||stable(keys(o).map(r=>r[0]))!==stable(keys(row.descriptors).map(r=>r[0])))fail('static shape/prototype');
  for(const [,k] of keys(o)){const d=Object.getOwnPropertyDescriptor(o,k),old=row.descriptors[k];
   if(d.enumerable!==old.enumerable||d.configurable!==old.configurable||('value'in d)!==('value'in old)||
    ('value'in d?(d.writable!==old.writable||!equal(d.value,old.value)):(d.get!==old.get||d.set!==old.set)))fail('static descriptor/value/identity');
  }
 }for(const row of this.nodes){const o=row.object;
  if(row.entries){const actual=isMap(o)?[...o]:[...o].map(x=>[x]);
   if(actual.length!==row.entries.length||actual.some((xs,i)=>xs.length!==row.entries[i].length||xs.some((x,j)=>!equal(x,row.entries[i][j]))))fail('static collection');}
 }return this.digest;}
}
function effective(o){const found=new Map();for(let p=o;p;p=Object.getPrototypeOf(p))for(const [,k] of keys(p))if(!found.has(k))found.set(k,Object.getOwnPropertyDescriptor(p,k));return found;}
function methodRoots(o,label){const out=[];for(const [k,d] of effective(o))for(const part of ['value','get','set'])if(typeof d[part]==='function')out.push([label+'.'+sym(k)+'.'+part,d[part]]);return out;}
function selected(e,cohort){
 const d=e.battle.dex,c=queueDomain(e,cohort).forward.payload.constructor.transport.control.closure;
 const sets={moves:new Set(['',...c.ids.moves]),species:new Set(['',...c.ids.species]),items:new Set(['',...c.ids.items]),
  abilities:new Set(['',...c.ids.abilities,'naturalcure']),conditions:new Set(['','brn','par','frz','fnt','flinch','protect','stall','grassyterrain','tailwind','recoil','drain','trickroom',...c.ids.species]),
  types:new Set(['',...Object.keys(d.data.TypeChart)]),natures:new Set(['',...Object.keys(d.data.Natures)])};
 // Potential-ability trapping checks inspect all listed abilities, not just the
 // chosen ability. Mega capability reads otherFormes even for non-Mega holders.
 for(const s of c.ids.species){const p=d.species.get(s);Object.values(p.abilities).forEach(a=>sets.abilities.add(id(a)));(p.otherFormes||[]).forEach(f=>sets.species.add(id(f)));}
 // Negative probes still retrieve their definitions before checking presence.
 // This literal overapproximation does not enable those effects: prior active
 // effect guards remain authoritative for the unchanged selected domain.
 const bodies=[...c.functions.map(f=>f.body),...[e.battle,e.battle.actions,e.battle.queue,e.battle.field,...e.battle.sides,...e.battle.sides.flatMap(s=>s.pokemon)].flatMap(o=>methodRoots(o,'probe').map(([,f])=>f.toString()))];
 for(const body of bodies)for(const m of body.matchAll(/(?:getVolatile|getPseudoWeather)\(\s*(['"])([^'"]+)\1/g))sets.conditions.add(id(m[2]));
 const definitions={};for(const [kind,values] of Object.entries(sets))definitions[kind]=Object.fromEntries([...values].sort().map(k=>[k,d[kind].get(k)]));
 definitions.formats=Object.fromEntries([...new Set([...e.battle.ruleTable.keys()].map(k=>k.replace(/^[+*-]/,'')))].sort().map(k=>[id(k),d.formats.get(k)]));
 return definitions;
}
function staticData(e,cohort){
 const b=e.battle,d=b.dex,defs=selected(e,cohort),views=['moves','species','items','abilities','conditions','types','natures','formats','stats','text'];
 const external=new Map([[d,'Dex'],...views.map(k=>[d[k],'Dex.'+k])]);
 const rawRules=[...new Set(Object.keys(defs.formats).flatMap(k=>[k,'gen'+d.gen+k]))].sort().map(k=>({key:k,descriptor:Object.getOwnPropertyDescriptor(d.data.Rulesets,k)}));
 const roots=[['format',b.format],['ruleTable',b.ruleTable],['TypeChart',d.data.TypeChart],['Scripts',d.data.Scripts],
  ...rawRules.map(r=>['rawRuleset.'+r.key,r.descriptor?.value]),
  ...Object.entries(defs).flatMap(([kind,rows])=>Object.entries(rows).map(([k,v])=>[kind+'.'+k,v])),
  ...methodRoots(d,'Dex'),...views.flatMap(k=>methodRoots(d[k],'Dex.'+k)),
  ...['Data','Condition','Ability','Item','Move','Species','Format','ModdedDex','toID','deepClone','deepFreeze','Multiset'].map(k=>['Dex.'+k,d[k]]),
  ...['shortNames','mediumNames','names'].map(k=>['stats.'+k,d.stats[k]])];
 const seal=new StaticSeal(roots,external),selectors=Object.fromEntries(['name','gen','parentMod','isBase','currentMod','dataDir'].map(k=>[k,d[k]]));
 return {defs,seal,views,selectors,rawRules,static:{schema:'native-dependencies-v1',fingerprint:seal.digest,selectors,
  definition_counts:Object.fromEntries(Object.entries(defs).map(([k,v])=>[k,Object.keys(v).length])),graph_nodes:seal.nodes.length}};
}
function domain(e,cohort){const s=staticData(e,cohort);return {queue:queueDomain(e,cohort),static:s.static,graph:s.seal.snapshot,
 lookup_ids:Object.fromEntries(Object.entries(s.defs).map(([k,v])=>[k,Object.keys(v)])),logging_metadata:require('./selfplay_logging_state').metadata(e)};}
function owner(o){if(isProxy(o))fail('owner proxy');return {object:o,proto:Object.getPrototypeOf(o),keys:keys(o).map(r=>r[0]),descriptors:Object.getOwnPropertyDescriptors(o)};}
function ownerCheck(c,ignored=[]){const o=c.object;if(isProxy(o)||Object.getPrototypeOf(o)!==c.proto||stable(keys(o).map(r=>r[0]))!==stable(c.keys))fail('owner shape');
 for(const [,k] of keys(o)){const a=Object.getOwnPropertyDescriptor(o,k),b=c.descriptors[k];if(a.enumerable!==b.enumerable||a.configurable!==b.configurable||('value'in a)!==('value'in b)||
  ('value'in a?(a.writable!==b.writable||!ignored.includes(k)&&!equal(a.value,b.value)):(a.get!==b.get||a.set!==b.set)))fail('owner descriptor/identity');}}
function loadDependencies(e,cohort,build){
 const fs=require('fs'),expected=JSON.parse(fs.readFileSync(build.artifacts['dependencies-domain.json'].path));
 if(bindings.has(e)||build.dependencies_extension!=='native-dependencies-logging-v1')fail('capture');
 const s=staticData(e,cohort),{logging_metadata,...expectedCore}=expected;if(hash({queue:queueDomain(e,cohort),static:s.static,graph:s.seal.snapshot,lookup_ids:Object.fromEntries(Object.entries(s.defs).map(([k,v])=>[k,Object.keys(v)]))})!==hash(expectedCore))fail('source graph');
 const b=e.battle,d=b.dex,restores=[],calls={},wrappers=[];
 const install=(o,k,fn)=>{const prior=Object.getOwnPropertyDescriptor(o,k);Object.defineProperty(o,k,{value:fn,writable:true,configurable:true,enumerable:false});wrappers.push([o,k,fn]);restores.push(()=>prior?Object.defineProperty(o,k,prior):delete o[k]);};
 for(const [kind,defs] of Object.entries(s.defs)){
  const v=d[kind],name=kind==='formats'?'get':'getByID',original=v[name],shapes=kind==='formats'?Object.fromEntries(Object.entries(defs).map(([k,x])=>[k,new StaticSeal([['format',x]],new Map([[b.ruleTable,'ruleTable']]))])):null;
  install(v,name,function(input,...args){
   if(this!==v)fail('foreign lookup receiver');
   if(kind==='formats'&&input&&typeof input==='object'){if(input!==b.format&&!Object.values(defs).includes(input))fail('foreign format argument');return original.call(this,input,...args);}
   const k=kind==='formats'?id(input):input;if(typeof k!=='string'||!Object.hasOwn(defs,k))fail('unbound lookup '+kind+':'+k);
   calls[kind+'.'+k]=(calls[kind+'.'+k]||0)+1;const out=original.call(this,input,...args);
   if(kind==='formats'){const actual=new StaticSeal([['format',out]],new Map([[b.ruleTable,'ruleTable']])),expected=shapes[k];
    if(actual.digest!==expected.digest||actual.nodes.some((r,i)=>r.proto!==expected.nodes[i].proto||typeof r.object==='function'&&r.object!==expected.nodes[i].object))fail('format lookup value/callable identity');}
   else if(out!==defs[k])fail('cache lookup identity');return out;
  });
 }
 // Future runtime paths have warmed finite data. Constructor/validator-only
 // traversal and generation helpers must not silently expand this closure.
 for(const [o,k] of [[d.species,'getFullLearnset'],[d.species,'getMovePool'],[d.species,'getLearnsetData'],[d.text,'get'],[d.formats,'load'],[d.formats,'validate'],[d.formats,'getRuleTable'],[d,'mod'],[d,'dataSearch']])if(typeof o[k]==='function')install(o,k,function(){fail('constructor-only helper '+k);});
 const owners=[owner(d),owner(d.data),...s.views.map(k=>owner(d[k]))],caches=[];
 for(const kind of Object.keys(s.defs)){const cacheName=Object.keys(d[kind]).find(k=>k.endsWith('Cache')&&d[kind][k] instanceof Map);
  if(cacheName&&kind!=='formats'){const cache=d[kind][cacheName];caches.push({kind,cache,keys:Object.keys(s.defs[kind]).filter(k=>cache.has(k)),values:s.defs[kind]});}}
 const formatCacheEntries=Object.keys(s.defs.formats).map(k=>({key:k,present:d.formats.rulesetCache.has(k),value:d.formats.rulesetCache.get(k)}));
 const c={...s,battle:b,dex:d,format:b.format,rules:b.ruleTable,owners,caches,formatCacheEntries,wrappers,calls,restores};bindings.set(e,c);guardDependencies(e);return c;
}
function guardDependencies(e){const c=bindings.get(e),b=e.battle;if(!c||b!==c.battle||b.dex!==c.dex||b.format!==c.format||b.ruleTable!==c.rules)fail('battle owners');
 for(const [o,k,fn] of c.wrappers)if(o[k]!==fn)fail('lookup wrapper identity');
 for(const own of c.owners)ownerCheck(own);
 c.seal.check();
 for(const r of c.rawRules){const a=Object.getOwnPropertyDescriptor(c.dex.data.Rulesets,r.key),b=r.descriptor;
  if(!!a!==!!b||a&&(a.enumerable!==b.enumerable||a.configurable!==b.configurable||a.writable!==b.writable||a.value!==b.value||a.get!==b.get||a.set!==b.set))fail('raw rule slot');}
 if(stable(Object.fromEntries(Object.keys(c.selectors).map(k=>[k,c.dex[k]])))!==stable(c.selectors))fail('selectors');
 for(const row of c.caches){if(isProxy(row.cache)||Object.getPrototypeOf(row.cache)!==Map.prototype)fail('cache prototype');for(const k of row.keys)if(row.cache.get(k)!==row.values[k])fail('cache entry '+row.kind+':'+k);}
 for(const r of c.formatCacheEntries)if(c.dex.formats.rulesetCache.has(r.key)!==r.present||c.dex.formats.rulesetCache.get(r.key)!==r.value)fail('format cache entry');
 return {...c.static};
}
function closeDependencies(e){const c=bindings.get(e);if(!c)fail('close');guardDependencies(e);for(const restore of c.restores.reverse())restore();bindings.delete(e);}
function perturbDependencies(e,profile){
 const allowed=['owners','values','caches','storage','methods','timestamp','combined'];if(!allowed.includes(profile))fail('witness profile');const c=bindings.get(e),b=e.battle,d=b.dex;let changed=0;guardDependencies(e);
 const exercise=(change,restore)=>{change();try{let rejected=false;try{guardDependencies(e);}catch(x){if(!/^Unsupported dependencies /.test(x.message))throw x;rejected=true;}if(!rejected)throw Error('Dependency witness accepted');changed++;}finally{restore();}guardDependencies(e);};
 const property=(o,k,v)=>{const old=Object.getOwnPropertyDescriptor(o,k);exercise(()=>Object.defineProperty(o,k,{value:v,writable:true,configurable:true,enumerable:old?.enumerable??true}),()=>old?Object.defineProperty(o,k,old):delete o[k]);};
 const map=(o,k,v)=>{const had=o.has(k),old=o.get(k);exercise(()=>o.set(k,v),()=>had?o.set(k,old):o.delete(k));};
 if(profile==='owners'||profile==='combined'){
  property(b,'dex',Object.assign(Object.create(Object.getPrototypeOf(d)),d));property(b,'format',Object.assign(Object.create(Object.getPrototypeOf(b.format)),b.format));property(d.data,'TypeChart',{...d.data.TypeChart});}
 if(profile==='values'||profile==='combined'){map(b.ruleTable.valueRules,'pickedteamsize','6');property(d.stats.names,'atk','foreign');property(d.data.Rulesets,'teampreview',{...d.data.Rulesets.teampreview});}
 if(profile==='caches'||profile==='combined'){map(d.moves.moveCache,'protect',{...d.moves.moveCache.get('protect')});property(d.moves,'getByID',new Proxy(d.moves.getByID,{}));map(d.formats.rulesetCache,'teampreview',d.formats.get('teampreview'));}
 return changed;
}
function perturbDiversityDefinitions(e){
 let rejected=0;const d=e.battle.dex;
 for(const [o,k,value] of [[d.conditions.get('tailwind'),'duration',9],[d.conditions.get('tailwind'),'onModifySpe',()=>1],[d.moves.get('highhorsepower'),'accuracy',99]]){
  const kind=k==='accuracy'?'moves':'conditions',view=d[kind],cache=Object.values(view).find(x=>x instanceof Map),id=o.id;
  if(!cache||cache.get(id)!==o)throw Error('Missing selected definition cache');
  cache.set(id,{...o,[k]:value});
  try{let blocked=false;try{guardDependencies(e);}catch(x){if(!/^Unsupported dependencies /.test(x.message))throw x;blocked=true;}if(!blocked)throw Error('New definition drift accepted');rejected++;}
  finally{cache.set(id,o);}guardDependencies(e);
 }return rejected;
}
module.exports={domain,StaticSeal,loadDependencies,guardDependencies,closeDependencies,perturbDependencies,perturbDiversityDefinitions};
if(require.main===module){
 const fs=require('fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env'),cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
 const Sim=loadEngine(process.argv[2]);
 const make=teams=>new ReferenceBattle(Sim,{format_id:cohort.format_id,teams,seed:[1,2,3,4],information_mode:'cts'});
 const e=make(cohort.teams.slice(0,2).map(t=>t.runtime)),value=domain(e,cohort);
 value.logging_metadata.sheet_fields=cohort.teams.flatMap(t=>require('./selfplay_logging_state').metadata(make([t.runtime,t.runtime])).sheet_fields.slice(0,6));
 fs.writeFileSync(process.argv[4],JSON.stringify(value));
}
