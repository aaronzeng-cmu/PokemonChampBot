"use strict";
// Original PRNG.random/Gen5RNG.next execute unchanged. Only audit wrappers added.
const {isProxy}=require('node:util').types;
const {StaticSeal}=require('./selfplay_dependencies_state');
const {bounds,roleFor}=require('./selfplay_chance_state');
const bindings=new WeakMap(),fail=m=>{throw Error('Unsupported gen5 '+m);};
const clone=x=>JSON.parse(JSON.stringify(x)),schema='native-gen5-stream-v1';
function own(o){if(isProxy(o))fail('proxy');return Object.getOwnPropertyDescriptors(o);}
function checkOwn(o,expected,seed){
 const actual=own(o),keys=Reflect.ownKeys(actual),old=Reflect.ownKeys(expected);
 if(keys.length!==old.length||keys.some(k=>!old.includes(k)))fail('keys');
 for(const k of old){const a=actual[k],z=expected[k];if(!('value'in a)||!('value'in z)||a.enumerable!==z.enumerable||a.configurable!==z.configurable||a.writable!==z.writable||a.value!==(k==='seed'?seed:z.value))fail('descriptor/identity');}
}
function checkSeed(c){
 if(isProxy(c.seed)||Object.getPrototypeOf(c.seed)!==Array.prototype)fail('seed owner');
 const ds=own(c.seed);if(Reflect.ownKeys(ds).join(',')!=='0,1,2,3,length')fail('seed keys');
 for(let i=0;i<4;i++){const d=ds[i];if(!('value'in d)||d.value!==c.values[i]||!Number.isInteger(d.value)||d.value<0||d.value>65535||!d.writable||!d.configurable||!d.enumerable)fail('seed data');}
 const d=ds.length;if(!('value'in d)||d.value!==4||!d.writable||d.configurable||d.enumerable)fail('seed length');
}
// Battle has dynamic fields; only PRNG roots participate in its descriptor seal.
function roots(c){for(const k of ['prng','prngSeed']){const a=Object.getOwnPropertyDescriptor(c.b,k),z=c.roots[k];if(!a||!('value'in a)||a.value!==z.value||a.writable!==z.writable||a.enumerable!==z.enumerable||a.configurable!==z.configurable)fail('battle root');}}
function guard(e){const c=bindings.get(e);if(!c||e.battle!==c.b)fail('capture');roots(c);
 if(Object.getPrototypeOf(c.p)!==c.pProto||Object.getPrototypeOf(c.r)!==c.rProto)fail('prototype owner');
 c.seal.check();checkOwn(c.p,c.pOwn);checkOwn(c.r,c.rOwn,c.seed);checkSeed(c);
 if(c.b.prngSeed!==c.startup.starting_seed||c.p.startingSeed!==c.startup.starting_seed)fail('starting seed');return c;
}
function attachGen5(e,startup,getTrace,getChannel,record){
 if(bindings.has(e))fail('duplicate capture');const b=e.battle,p=b.prng,r=p.rng;
 const originalRandom=p.random,originalNext=r.next,oldRandom=Object.getOwnPropertyDescriptor(p,'random'),oldNext=Object.getOwnPropertyDescriptor(r,'next');
 const c={b,p,r,startup:clone(startup),getTrace,getChannel,record,seed:r.seed,values:[...r.seed],words:[],semantic:[],sourceTrace:getTrace(),active:false,
  roots:Object.fromEntries(['prng','prngSeed'].map(k=>[k,Object.getOwnPropertyDescriptor(b,k)])),pProto:Object.getPrototypeOf(p),rProto:Object.getPrototypeOf(r),oldRandom,oldNext};
 const sync=()=>{const xs=getTrace();if(xs!==c.sourceTrace){c.sourceTrace=xs;c.semantic=[];}};
 Object.defineProperty(r,'next',{configurable:true,writable:true,value:function(){
  if(this!==r||!c.active)fail('direct/foreign next');guard(e);
  const value=originalNext.call(this);c.seed=r.seed;c.values=[...r.seed];c.words.push(value);record(value);return value;
 }});
 Object.defineProperty(p,'random',{configurable:true,writable:true,value:function(from,to){
  if(this!==p||c.active)fail('foreign/reentrant random');guard(e);sync();
  const [a,z]=bounds(from,to),channel=getChannel(),role=roleFor(e,channel,new Error().stack),before=c.words.length;
  c.active=true;let result;try{result=originalRandom.call(this,from,to);}finally{c.active=false;}
  if(c.words.length!==before+1)fail('word cardinality');
  const word=c.words[before],last=getTrace().at(-1);if(!last||last.word!==word||last.channel!==channel)fail('metadata ownership');
  c.semantic.push({channel,occurrence:last.occurrence,word,role,from:a,to:z,result});guard(e);return result;
 }});
 c.pOwn=own(p);c.rOwn=own(r);c.seal=new StaticSeal([['PRNG.prototype',c.pProto],['Gen5.prototype',c.rProto],['Array.prototype',Array.prototype],['Math',Math]]);
 bindings.set(e,c);guard(e);return true;
}
function state(e){const c=guard(e);if(c.getTrace()!==c.sourceTrace){c.sourceTrace=c.getTrace();c.semantic=[];}
 const trace=c.getTrace().filter(t=>t.channel!==undefined);if(trace.length!==c.semantic.length||trace.some((t,i)=>t.word!==c.semantic[i].word))fail('semantic trace');
 return {startup:clone(c.startup),semantic:clone(c.semantic)};
}
function stream(e){const c=guard(e);return {schema,enabled:true,starting_seed:c.startup.starting_seed.split(',').map(Number),entry_seed:[...c.startup.entry_seed],cursor:[...c.values],position:c.startup.draws.length+c.words.length,post_entry_words:[...c.words]};}
function preview(startup,enabled){return enabled?{schema,enabled:true,starting_seed:startup.starting_seed.split(',').map(Number),entry_seed:null,cursor:[...startup.preview_seed],position:startup.draws.length,post_entry_words:[]}:{schema,enabled:false};}
function perturb(e,profile){if(!['owners','seed','methods','combined'].includes(profile))fail('profile');const c=guard(e);let rejected=0;
 const property=(o,k,value)=>{const old=Object.getOwnPropertyDescriptor(o,k);Object.defineProperty(o,k,{value,writable:true,configurable:true,enumerable:old?.enumerable??true});try{let caught=false;try{guard(e);}catch(x){if(!/^Unsupported (gen5|dependencies) /.test(x.message))throw x;caught=true;}if(!caught)throw Error('Gen5 tamper accepted');rejected++;}finally{old?Object.defineProperty(o,k,old):delete o[k];}guard(e);};
 if(profile==='owners'||profile==='combined'){property(c.b,'prng',Object.assign(Object.create(c.pProto),c.p));property(c.p,'rng',new Proxy(c.r,{}));}
 if(profile==='seed'||profile==='combined'){property(c.b,'prngSeed','0,0,0,0');property(c.p,'startingSeed','0,0,0,0');property(c.r,'seed',[...c.seed]);property(c.seed,'0',c.values[0]^1);}
 if(profile==='methods'||profile==='combined'){property(c.r,'next',new Proxy(c.r.next,{}));property(c.p,'random',new Proxy(c.p.random,{}));}return rejected;
}
function close(e){const c=guard(e);for(const [o,k,d] of [[c.p,'random',c.oldRandom],[c.r,'next',c.oldNext]])d?Object.defineProperty(o,k,d):delete o[k];bindings.delete(e);}
module.exports={attachGen5,guard,state,stream,preview,perturb,close};
