"use strict";
const {isProxy}=require('node:util').types;
const {StaticSeal}=require('./selfplay_dependencies_state');
const {stable}=require('./selfplay_omission_state');
const bindings=new WeakMap(),BUDGET=450,BACKLOG=950;
const fail=m=>{throw Error('Unsupported logging '+m);};
function normalize(lines){return lines.map(line=>{
 if(typeof line!=='string')fail('line type');if(line.startsWith('|t:|')){if(!/^\|t:\|\d+$/.test(line))fail('timestamp');return '|t:|<wall-clock>';}
 return line;
});}
function metadata(e){
 const b=e.battle,first=b.log.findIndex(s=>s.startsWith('|poke|')),last=b.log.findLastIndex(s=>s.startsWith('|poke|'));
 if(first<0||last-first!==11||b.log.some(s=>s.startsWith('|showteam|')))fail('constructor metadata stage');
 const sheets=b.sides.flatMap(side=>side.pokemon.map(p=>{const s=p.set,fields=e.Sim.Teams.pack([{name:'',species:s.species,item:s.item,ability:s.ability,moves:s.moves,nature:s.nature,
  gender:p.gender,evs:null,ivs:null,level:s.level,teraType:s.teraType}]).split('|');if(fields.length<8)fail('sheet fields');fields[7]='<gender>';return fields;}));
 return {prefix:normalize(b.log.slice(0,first)),suffix:normalize(b.log.slice(last+1)),sheet_fields:sheets,
  entry_prefix:['|','|t:|<wall-clock>','|teamsize|p1|4','|teamsize|p2|4','|start','|split|p1','|uhtmlchange|otsrequest|','','|split|p2','|uhtmlchange|otsrequest|',''],
  atomic_line_budget:BUDGET,maximum_backlog:BACKLOG};
}
function attachLogging(e){
 const b=e.battle;if(bindings.has(e))fail('capture');const restores=[],wrappers=[],counts={event_calls:0,max_backlog:0,max_submission_lines:0,submissions:0,flushes:0};
 const install=(k,value)=>{const old=Object.getOwnPropertyDescriptor(b,k);Object.defineProperty(b,k,{value,writable:true,configurable:true,enumerable:false});wrappers.push([k,value]);restores.push(()=>old?Object.defineProperty(b,k,old):delete b[k]);};
 const event=b.singleEvent,commit=b.commitChoices,send=b.sendUpdates;
 install('singleEvent',function(...args){const backlog=this.log.length-this.sentLogPos;counts.event_calls++;counts.max_backlog=Math.max(counts.max_backlog,backlog);
  if(backlog>BACKLOG)fail('proved backlog exceeded');return event.apply(this,args);});
 install('commitChoices',function(...args){const start=this.log.length;const out=commit.apply(this,args),lines=this.log.length-start;
  counts.submissions++;counts.max_submission_lines=Math.max(counts.max_submission_lines,lines);if(lines>BUDGET)fail('proved submission bound exceeded');return out;});
 install('sendUpdates',function(...args){const old=this.sentLogPos,out=send.apply(this,args);if(this.sentLogPos!==old)counts.flushes++;return out;});
 const methods=['add','addSplit','addMove','attrLastMove','retargetLastMove','turnLoop','showOpenTeamSheets','send'];
 const captured=methods.map(k=>[k,b[k]]),seal=new StaticSeal(captured.map(([k,f])=>[k,f]));
 const c={b,log:b.log,wrappers,captured,seal,restores,counts};bindings.set(e,c);loggingState(e);return c;
}
function loggingState(e){const c=bindings.get(e),b=e.battle;if(!c||b!==c.b||b.log!==c.log||isProxy(b.log)||Object.getPrototypeOf(b.log)!==Array.prototype||
 b.inputLog===b.log||b.messageLog===b.log||!Number.isSafeInteger(b.sentLogPos)||b.sentLogPos<0||b.sentLogPos>b.log.length)fail('owner/cursor');
 const ks=Reflect.ownKeys(b.log);if(ks.length!==b.log.length+1||ks.some((k,i)=>k!==(i===b.log.length?'length':String(i))))fail('array shape');
 for(const k of ks){const d=Object.getOwnPropertyDescriptor(b.log,k);if(!('value'in d)||!d.writable||d.enumerable!==(k!=='length')||d.configurable===(k==='length'))fail('array descriptor');}
 for(const [k,f] of [...c.wrappers,...c.captured])if(b[k]!==f)fail('implementation identity');c.seal.check();
 if(b.log.length-b.sentLogPos>500)fail('post-submission backlog');
 return {schema:'native-logging-v1',lines:normalize(b.log),sent_log_pos:b.sentLogPos};
}
function loggingAudit(e){const c=bindings.get(e);if(!c)fail('audit');return {...c.counts};}
function closeLogging(e){const c=bindings.get(e);if(!c)fail('close');loggingState(e);for(const f of c.restores.reverse())f();bindings.delete(e);}
function perturbLogging(e,profile,ordinal){
 const allowed=['owners','values','caches','storage','methods','timestamp','combined'];if(!allowed.includes(profile))fail('witness profile');const b=e.battle;let rejected=0,timestamps=0;loggingState(e);
 const property=(o,k,v)=>{const old=Object.getOwnPropertyDescriptor(o,k);Object.defineProperty(o,k,{value:v,writable:true,configurable:true,enumerable:old?.enumerable??true});
  try{let blocked=false;try{loggingState(e);}catch(x){if(!/^Unsupported logging /.test(x.message))throw x;blocked=true;}if(!blocked)throw Error('Logging witness accepted');rejected++;}
  finally{if(old)Object.defineProperty(o,k,old);else delete o[k];}loggingState(e);};
 if(profile==='storage'||profile==='combined'){property(b,'log',[...b.log]);property(b,'log',new Proxy(b.log,{}));property(b,'sentLogPos',-1);}
 if(profile==='methods'||profile==='combined'){property(b,'add',new Proxy(b.add,{}));property(b,'singleEvent',new Proxy(b.singleEvent,{}));}
 if(profile==='timestamp'||profile==='combined')for(let i=0;i<b.log.length;i++)if(b.log[i].startsWith('|t:|')){b.log[i]='|t:|'+(ordinal+123);timestamps++;}
 loggingState(e);return {rejected,timestamps};
}
module.exports={normalize,metadata,attachLogging,loggingState,loggingAudit,closeLogging,perturbLogging,BUDGET,BACKLOG};
