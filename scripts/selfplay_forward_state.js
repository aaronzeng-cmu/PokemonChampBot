"use strict";
const {domain:payloadDomain}=require('./selfplay_payload_state');
const {hash,stable}=require('./selfplay_omission_state');
const bindings=new WeakMap();
const dispatcherNames=['fieldEvent','speedSort','runAction'];
const profiles=['roots','methods','dispatchers','tables','combined'];
function fail(message){throw Error('Unsupported forward '+message);}
function descriptorShape(o){
  return Reflect.ownKeys(o).map(k=>{
    if(typeof k!=='string')fail('symbol property');const d=Object.getOwnPropertyDescriptor(o,k);
    return [k,{enumerable:d.enumerable,configurable:d.configurable,...('value'in d?{writable:d.writable,kind:typeof d.value==='function'?'function':'data'}:{kind:'accessor',get:!!d.get,set:!!d.set})}];
  }).sort(([a],[b])=>a.localeCompare(b));
}
function methodRows(o){
  const seen=new Set(),rows=[];
  for(let current=o;current&&current!==Object.prototype;current=Object.getPrototypeOf(current))for(const k of Reflect.ownKeys(current)){
    if(typeof k!=='string')fail('symbol method');if(seen.has(k))continue;seen.add(k);
    const d=Object.getOwnPropertyDescriptor(current,k);
    for(const part of ['value','get','set'])if(typeof d[part]==='function')rows.push({key:k,part,fn:d[part]});
  }return rows.sort((a,b)=>(a.key+':'+a.part).localeCompare(b.key+':'+b.part));
}
function objectDomain(o){
  const prototypes=[];for(let current=Object.getPrototypeOf(o);current&&current!==Object.prototype;current=Object.getPrototypeOf(current))prototypes.push(descriptorShape(current));
  return {own:descriptorShape(o),prototypes,methods:methodRows(o).map(({key,part,fn})=>({key,part,body:fn.toString()}))};
}
function domain(e,cohort){
  const b=e.battle;
  return {payload:payloadDomain(e,cohort),field:objectDomain(b.field),sides:b.sides.map(objectDomain),actions:objectDomain(b.actions),
    action_tables:{MAX_MOVES:{...b.actions.MAX_MOVES},Z_MOVES:{...b.actions.Z_MOVES}},
    wrapper_factories:{ordering:installForwardOrdering.toString(),residual:installForwardResidual.toString()},
    dispatchers:Object.fromEntries(dispatcherNames.map(k=>[k,b[k].toString()]))};
}
function capture(o){const prototypes=[];for(let current=Object.getPrototypeOf(o);current&&current!==Object.prototype;current=Object.getPrototypeOf(current))prototypes.push(current);return {object:o,prototypes,domain:objectDomain(o),methods:methodRows(o)};}
function loadForwardDomain(e,cohort,build){
  const fs=require('node:fs'),actual=domain(e,cohort),expected=JSON.parse(fs.readFileSync(build.artifacts['forward-domain.json'].path,'utf8'));
  if(bindings.has(e)||build.forward_extension!=='native-forward-v1'||hash(actual)!==hash(expected))fail('closure/capture');
  const b=e.battle;bindings.set(e,{battle:b,dex:b.dex,field:capture(b.field),sides:b.sides,sideObjects:b.sides.map(capture),actions:capture(b.actions),
    tables:{MAX_MOVES:b.actions.MAX_MOVES,Z_MOVES:b.actions.Z_MOVES},tableKeys:Object.fromEntries(Object.keys(actual.action_tables).map(k=>[k,Object.keys(actual.action_tables[k])])),raw:Object.fromEntries(dispatcherNames.map(k=>[k,b[k]])),dispatch:Object.fromEntries(dispatcherNames.map(k=>[k,b[k]])),stage:0,context:null});return actual;
}
function guardObject(o,c){
  if(o!==c.object||stable(descriptorShape(o))!==stable(c.domain.own))fail('object/method shape');
  let prototype=Object.getPrototypeOf(o);for(let i=0;i<c.prototypes.length;i++){if(prototype!==c.prototypes[i]||stable(descriptorShape(prototype))!==stable(c.domain.prototypes[i]))fail('prototype identity/shape');prototype=Object.getPrototypeOf(prototype);}if(prototype!==Object.prototype)fail('prototype tail');
  const rows=methodRows(o);if(rows.length!==c.methods.length)fail('method count');for(let i=0;i<rows.length;i++)if(rows[i].key!==c.methods[i].key||rows[i].part!==c.methods[i].part||rows[i].fn!==c.methods[i].fn)fail('method identity');
}
function guardCore(e){
  const c=bindings.get(e),b=e.battle;if(!c||b!==c.battle)fail('missing/foreign capture');
  if(b.sides!==c.sides||!Array.isArray(b.sides)||b.sides.length!==2||Reflect.ownKeys(b.sides).join(',')!=='0,1,length')fail('side array');
  guardObject(b.field,c.field);guardObject(b.actions,c.actions);
  if(b.field.battle!==b||b.actions.battle!==b||b.actions.dex!==b.dex||b.dex!==c.dex)fail('forward owner');
  for(let i=0;i<2;i++){const s=b.sides[i];guardObject(s,c.sideObjects[i]);if(s.n!==i||s.battle!==b||s.foe!==b.sides[1-i]||s.allySide!==null)fail('side owner/order');}
  for(const name of ['MAX_MOVES','Z_MOVES']){
    const table=b.actions[name],expected=c.tables[name];if(table!==expected||Object.getPrototypeOf(table)!==Object.prototype)fail('action table owner/shape');
    // Expected key set is frozen separately; unknown undefined keys cannot hide in JSON.
    const keys=Reflect.ownKeys(table);if(stable(keys)!==stable(c.tableKeys[name]))fail('action table keys');
    for(const k of keys){const d=Object.getOwnPropertyDescriptor(table,k);if(!('value'in d)||typeof d.value!=='string'||!d.enumerable||!d.configurable||!d.writable)fail('action table value');}
  }
  for(const k of dispatcherNames)if(b[k]!==c.dispatch[k])fail('dispatcher identity');return c;
}
function guardForward(e){
  const c=guardCore(e),count=e.battle.sides.reduce((n,s)=>n+s.pokemon.length,0);
  if(c.stage===0){if(count!==12)fail('entry instrumentation missing');}
  else if(c.stage!==2||count!==8||c.context.fieldEvent!==''||c.context.getChannel()!==7)fail('dispatcher boundary/context');return true;
}
function installForwardOrdering(e,all,getTrace,getChannel,setChannel){
  const c=guardCore(e),b=e.battle;if(c.stage!==0||b.speedSort!==c.raw.speedSort||b.fieldEvent!==c.raw.fieldEvent||typeof getTrace!=='function'||typeof getChannel!=='function'||typeof setChannel!=='function')fail('ordering install');
  const ctx={fieldEvent:'',getChannel,setChannel},oldSort=c.raw.speedSort,oldField=c.raw.fieldEvent;
  b.fieldEvent=function(event,...args){const old=ctx.fieldEvent;ctx.fieldEvent=event;try{return oldField.call(this,event,...args);}finally{ctx.fieldEvent=old;}};
  b.speedSort=function(...args){
    const old=ctx.getChannel(),caller=new Error().stack.split('\n')[2];
    ctx.setChannel(/BattleQueue\.sort/.test(caller)?8:ctx.fieldEvent==='Residual'&&/Battle\.fieldEvent/.test(caller)?9:10);
    const before=ctx.getChannel()===9?args[0].map(h=>({effect:h.effect?.id,uid:all.indexOf(h.effectHolder),speed:h.speed,order:h.order,subOrder:h.subOrder})):null;
    try{return oldSort.apply(this,args);}finally{if(before)getTrace().push({kind:'residual-handlers',before});ctx.setChannel(old);}
  };
  c.dispatch.fieldEvent=b.fieldEvent;c.dispatch.speedSort=b.speedSort;c.context=ctx;c.stage=1;
}
function installForwardResidual(e){
  const c=guardCore(e),b=e.battle;if(c.stage!==1||b.runAction!==c.raw.runAction)fail('residual install');const old=c.raw.runAction;e.__auditResidualCompleted=false;
  b.runAction=function(a,...args){const result=old.call(this,a,...args);if(a.choice==='residual'&&!this.ended)e.__auditResidualCompleted=true;return result;};
  c.dispatch.runAction=b.runAction;c.stage=2;
}
function forwardState(e){
  guardForward(e);const b=e.battle,c=bindings.get(e);
  return {schema:'native-forward-v1',field:{id:b.field.id,battle:0},sides:b.sides.map(s=>({n:s.n,battle:0,foe:s.foe.n,ally:null})),
    actions:{battle:0,dex:'current',tables:{MAX_MOVES:{...b.actions.MAX_MOVES},Z_MOVES:{...b.actions.Z_MOVES}}},dispatch_phase:c.stage===0?'preview':'retained'};
}
// All diagnostic mutations reject before any accepted step, then restore exact references/descriptors.
function perturbForward(e,profile){
  if(!profiles.includes(profile))throw Error('Unknown forward witness profile');guardForward(e);const b=e.battle,c=bindings.get(e);let rejected=0;
  const check=(o,k,value)=>{const descriptor=Object.getOwnPropertyDescriptor(o,k);Object.defineProperty(o,k,{value,writable:true,configurable:true,enumerable:descriptor?.enumerable??true});try{let caught=false;try{guardForward(e);}catch(x){if(!/^Unsupported forward /.test(x.message))throw x;caught=true;}if(!caught)throw Error('Forward tamper accepted');rejected++;}finally{if(descriptor)Object.defineProperty(o,k,descriptor);else delete o[k];}guardForward(e);};
  const groups=profile==='combined'?profiles.slice(0,-1):[profile];for(const group of groups){
    if(group==='roots'){check(b,'field',Object.assign(Object.create(Object.getPrototypeOf(b.field)),b.field));check(b,'sides',[...b.sides]);check(b,'actions',Object.assign(Object.create(Object.getPrototypeOf(b.actions)),b.actions));}
    if(group==='methods'){for(const [o,k] of [[b.field,'effectiveTerrain'],[b.sides[0],'chooseMove'],[b.actions,'switchIn']]){const original=o[k];check(o,k,new Proxy(original,{}));}}
    if(group==='dispatchers')for(const k of dispatcherNames)check(b,k,new Proxy(b[k],{}));
    if(group==='tables'){check(b.actions.MAX_MOVES,'diagnosticUnknown',undefined);check(b.actions,'Z_MOVES',{...b.actions.Z_MOVES});}
  }return rejected;
}
module.exports={domain,loadForwardDomain,guardForward,forwardState,installForwardOrdering,installForwardResidual,perturbForward,profiles};
if(require.main===module){const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env'),cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8')),e=new ReferenceBattle(loadEngine(process.argv[2]),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});fs.writeFileSync(process.argv[4],JSON.stringify(domain(e,cohort)));}
