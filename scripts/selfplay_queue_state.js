"use strict";
const {domain:forwardDomain}=require('./selfplay_forward_state');
const {hash,stable}=require('./selfplay_omission_state');
const {isProxy}=require('node:util').types;
const bindings=new WeakMap(),profiles=['root','methods','actions','moves','combined'];
const fail=m=>{throw Error('Unsupported queue '+m);};
const keyName=k=>typeof k==='string'?k:k===Symbol.iterator?'@@iterator':k===Symbol.toStringTag?'@@toStringTag':k===Symbol.unscopables?'@@unscopables':fail('unknown symbol');
function shape(o){if(isProxy(o))fail('proxy object');return Reflect.ownKeys(o).map(k=>{const d=Object.getOwnPropertyDescriptor(o,k);return [keyName(k),{e:d.enumerable,c:d.configurable,...('value'in d?{w:d.writable,f:typeof d.value==='function'}:{g:!!d.get,s:!!d.set})}];}).sort(([a],[b])=>a.localeCompare(b));}
function methods(o){const seen=new Set(),rows=[];for(let p=o;p&&p!==Object.prototype;p=Object.getPrototypeOf(p))for(const k of Reflect.ownKeys(p)){
 const name=keyName(k);if(seen.has(name))continue;seen.add(name);const d=Object.getOwnPropertyDescriptor(p,k);for(const part of ['value','get','set'])if(typeof d[part]==='function')rows.push({key:name,part,fn:d[part]});
 }return rows.sort((a,b)=>(a.key+':'+a.part).localeCompare(b.key+':'+b.part));}
function protoDomain(p){const xs=[];for(let x=p;x&&x!==Object.prototype;x=Object.getPrototypeOf(x))xs.push(shape(x));return {shapes:xs,methods:methods(p).map(({key,part,fn})=>({key,part,body:fn.toString()}))};}
function captureProto(p){const refs=[];for(let x=p;x&&x!==Object.prototype;x=Object.getPrototypeOf(x))refs.push(x);return {p,refs,domain:protoDomain(p),methods:methods(p)};}
function guardProto(p,c){if(p!==c.p)fail('prototype identity');let x=p;for(let i=0;i<c.refs.length;i++){if(x!==c.refs[i]||stable(shape(x))!==stable(c.domain.shapes[i]))fail('prototype shape');x=Object.getPrototypeOf(x);}if(x!==Object.prototype)fail('prototype tail');const rows=methods(p);if(rows.length!==c.methods.length||rows.some((r,i)=>r.key!==c.methods[i].key||r.part!==c.methods[i].part||r.fn!==c.methods[i].fn))fail('prototype method identity');}
function descriptors(o,array=false){
 if(isProxy(o))fail('proxy data');
 const keys=Reflect.ownKeys(o);if(array&&(!Array.isArray(o)||Object.getPrototypeOf(o)!==Array.prototype||keys.length!==o.length+1||keys.some((k,i)=>k!==(i===o.length?'length':String(i)))))fail('array keys');
 for(const k of keys){if(typeof k!=='string')fail('data symbol');const d=Object.getOwnPropertyDescriptor(o,k);if(!('value'in d)||!d.writable||d.enumerable!==(k!=='length'||!array)||d.configurable===(k==='length'&&array))fail('data descriptor');}
 return keys.filter(k=>!array||k!=='length');
}
function token(v,context,path,owned){
 if(v===undefined)return {t:'undefined'};if(v===null)return {t:'null'};
 if(typeof v==='string'||typeof v==='boolean')return {t:typeof v,v};
 if(typeof v==='number'){if(!Number.isFinite(v))fail('nonfinite number');return {t:'number',v:Object.is(v,-0)?'-0':String(v)};}
 if(typeof v==='function'){
   const expected=context.functions.get(path);if(context.capture)context.functions.set(path,v);else if(v!==expected)fail('callback identity');
   return {t:'function',v:hash(v.toString())};
 }
 if(typeof v!=='object')fail('value type');if(isProxy(v))fail('proxy data');if(owned.has(v)||context.blocked?.has(v))fail('mutable alias');owned.add(v);
 const proto=Object.getPrototypeOf(v),array=Array.isArray(v);if(proto!==Object.prototype&&proto!==Array.prototype&&proto!==context.movePrototype)fail('data prototype');
 const keys=descriptors(v,array);if(array)return {t:'array',v:v.map((x,i)=>token(x,context,path+'.'+i,owned))};
 return {t:'object',p:proto===Object.prototype?'Object':'DataMove',v:Object.fromEntries(keys.map(k=>[k,token(v[k],context,path+'.'+k,owned)]))};
}
function makeTemplates(e,cohort){
 const ids=forwardDomain(e,cohort).payload.constructor.transport.control.closure.ids.moves,templates={},functions=new Map(),objects=new Set();let movePrototype=null;
 for(const id of ids){const value=e.battle.dex.getActiveMove(id);if(movePrototype&&Object.getPrototypeOf(value)!==movePrototype)fail('different Move prototype');movePrototype=Object.getPrototypeOf(value);
  templates[id]=token(value,{functions,capture:true,movePrototype},id,objects);
 }return {templates,functions,objects,movePrototype};
}
function domain(e,cohort){const t=makeTemplates(e,cohort);return {forward:forwardDomain(e,cohort),queue:{own:shape(e.battle.queue),prototype:protoDomain(Object.getPrototypeOf(e.battle.queue))},move_prototype:protoDomain(t.movePrototype),array_prototype:protoDomain(Array.prototype),moves:t.templates};}
function loadQueueDomain(e,cohort,build){
 const fs=require('node:fs'),actual=domain(e,cohort),expected=JSON.parse(fs.readFileSync(build.artifacts['queue-domain.json'].path,'utf8'));
 if(bindings.has(e)||build.queue_extension!=='native-queue-v1'||hash(actual)!==hash(expected))fail('closure/capture');
 const b=e.battle,t=makeTemplates(e,cohort),definitionObjects=new Set();
 const visit=v=>{if(!v||typeof v!=='object'||definitionObjects.has(v))return;definitionObjects.add(v);for(const d of Object.values(Object.getOwnPropertyDescriptors(v)))if('value'in d)visit(d.value);};
 for(const id of Object.keys(t.templates))visit(b.dex.moves.get(id));
 bindings.set(e,{battle:b,queue:b.queue,own:shape(b.queue),methods:methods(b.queue),queueProto:captureProto(Object.getPrototypeOf(b.queue)),moveProto:captureProto(t.movePrototype),arrayProto:captureProto(Array.prototype),...t,definitionObjects});return actual;
}
function blockedObjects(e,c){
 const blocked=new Set([...c.objects,...c.definitionObjects]),b=e.battle,choices=new Set(b.sides.map(s=>s.choice));
 const visit=v=>{if(!v||typeof v!=='object'||v===b.dex||v===b.queue||blocked.has(v))return;blocked.add(v);
  const ds=Object.getOwnPropertyDescriptors(v);for(const k of Reflect.ownKeys(ds)){const d=ds[k];if(!('value'in d))continue;if(choices.has(v)&&k==='actions'){blocked.add(d.value);continue;}visit(d.value);}
 };
 visit(b);visit(e.rosters);return blocked;
}
function queueState(e){
 const c=bindings.get(e),b=e.battle;if(!c||b!==c.battle||b.queue!==c.queue||b.queue.battle!==b||stable(shape(b.queue))!==stable(c.own))fail('owner/shape');
 guardProto(Object.getPrototypeOf(b.queue),c.queueProto);guardProto(c.movePrototype,c.moveProto);guardProto(Array.prototype,c.arrayProto);
 const rows=methods(b.queue);if(rows.length!==c.methods.length||rows.some((r,i)=>r.fn!==c.methods[i].fn||r.key!==c.methods[i].key||r.part!==c.methods[i].part))fail('queue method identity');
 descriptors(b.queue.list,true);const blocked=blockedObjects(e,c),owned=new Set([b.queue.list]);if(blocked.has(b.queue.list))fail('aliased queue list');
 const all=e.rosters.flatMap((rs,s)=>rs.map(r=>b.sides[s].pokemon.find(p=>p.set.name===r.id)||null));
 const ref=(x,kind)=>{const i=kind==='pokemon'?all.indexOf(x):b.sides.indexOf(x);if(!x||i<0)fail('foreign/pruned reference');return {t:kind,v:i};};
 const actions=b.queue.list.map(a=>{
  if(!a||isProxy(a)||Object.getPrototypeOf(a)!==Object.prototype||owned.has(a)||blocked.has(a))fail('action prototype/alias');owned.add(a);const keys=descriptors(a),choice=a.choice;
  if(!['start','move','residual'].includes(choice)||choice==='start'&&b.sides.some(s=>s.pokemon.length!==6)||choice!=='start'&&b.sides.some(s=>s.pokemon.length!==4))fail('boundary action kind/stage');
  const fields={};for(const k of keys){
   const x=a[k];if(['pokemon','originalTarget','target'].includes(k))fields[k]=x===null?{t:'null'}:ref(x,'pokemon');
   else if(k==='side')fields[k]=ref(x,'side');
   else if(k==='move'){
    if(!x||!Object.hasOwn(c.templates,x.id)||Object.getPrototypeOf(x)!==c.movePrototype)fail('Move id/prototype');
    fields[k]=token(x,{functions:c.functions,capture:false,movePrototype:c.movePrototype,blocked},x.id,owned);
   }else fields[k]=token(x,{functions:new Map(),capture:false,movePrototype:c.movePrototype,blocked},'action.'+k,owned);
  }return {t:'object',p:'Object',v:fields};
 });
 return {schema:'native-queue-v1',battle:0,actions};
}
function perturbQueue(e,profile){
 if(!profiles.includes(profile))throw Error('Unknown queue witness profile');queueState(e);const b=e.battle;let changed=0;
 const check=(o,k,value)=>{const before=Object.getOwnPropertyDescriptor(o,k);Object.defineProperty(o,k,{value,writable:true,configurable:true,enumerable:before?.enumerable??true});try{let rejected=false;try{queueState(e);}catch(x){if(!/^Unsupported queue /.test(x.message))throw x;rejected=true;}if(!rejected)throw Error('Queue tamper accepted');changed++;}finally{if(before)Object.defineProperty(o,k,before);else delete o[k];}queueState(e);};
 const groups=profile==='combined'?profiles.slice(0,-1):[profile];for(const group of groups){
  if(group==='root'){check(b,'queue',Object.assign(Object.create(Object.getPrototypeOf(b.queue)),b.queue));check(b.queue,'battle',{});}
  if(group==='methods'){check(b.queue,'resolveAction',new Proxy(b.queue.resolveAction,{}));check(b.queue,'sort',new Proxy(b.queue.sort,{}));}
  if(group==='actions')for(const a of b.queue.list)if(a.pokemon)check(a,'pokemon',{});
  if(group==='moves')for(const a of b.queue.list)if(a.move){check(a.move,'flags',b.field.pseudoWeather);const k=Object.keys(a.move).find(k=>typeof a.move[k]==='function');if(k)check(a.move,k,new Proxy(a.move[k],{}));}
 }return changed;
}
module.exports={domain,loadQueueDomain,queueState,perturbQueue,profiles};
if(require.main===module){const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env'),cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8')),e=new ReferenceBattle(loadEngine(process.argv[2]),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});fs.writeFileSync(process.argv[4],JSON.stringify(domain(e,cohort)));}
