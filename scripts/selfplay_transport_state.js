"use strict";
const {domain:controlDomain}=require('./selfplay_control_state');
const {hash,stable}=require('./selfplay_omission_state');
const profiles=['output_history','move_cursor','startup_flag','combined'];
function domain(e,cohort){return {control:controlDomain(e,cohort),noop_send:e.battle.send.toString()};}
function loadTransportDomain(e,cohort,build){
  const fs=require('node:fs'),expected=JSON.parse(fs.readFileSync(build.artifacts['transport-domain.json'].path,'utf8')),actual=domain(e,cohort);
  if(build.transport_extension!=='native-transport-v1'||hash(actual)!==hash(expected))throw Error('Unsupported transport closure');return actual;
}
function guardTransport(e,domain){
  const b=e.battle;
  if(!b.started||b.id!==''||b.debugMode!==false||b.forceRandomChance!==null||b.strictChoices!==false||b.rated!==false||b.reportExactHP!==false||b.reportPercentages!==false||!(b.hints instanceof Set)||b.hints.size!==0||b.send.toString()!==domain.noop_send)throw Error('Unsupported transport constructor/output context');
  if(!Array.isArray(b.inputLog)||!Array.isArray(b.messageLog)||typeof b.sentRequests!=='boolean'||typeof b.sentEnd!=='boolean'||typeof b.deserialized!=='boolean'||!Number.isInteger(b.lastMoveLine))throw Error('Unsupported transport history type');
  return true;
}
function transportState(e){
  const b=e.battle;
  // Exact raw JSON, including optional/unknown keys. No whitelist or DTO projection.
  const requests=JSON.parse(JSON.stringify(b.sides.map(s=>s.activeRequest)));
  return {schema:'native-transport-v1',requests,sides:b.sides.map(s=>({id:s.id,name:s.name,n:s.n})),
    mons:e.rosters.flatMap((rs,s)=>rs.map(r=>{const p=b.sides[s].pokemon.find(p=>p.set.name===r.id);if(!p)return null;
      return {name:p.name,fullname:p.fullname,details:p.details,level:p.level,gender:p.gender,pokeball:p.pokeball};}))};
}
function perturbTransport(e,profile,ordinal){
  if(!profiles.includes(profile))throw Error('Unknown transport witness profile');let changed=0;const b=e.battle;
  const set=(k,v)=>{if(stable(b[k])!==stable(v))changed++;b[k]=v;};
  if(profile==='output_history'||profile==='combined'){
    set('inputLog',[`>diagnostic-history ${ordinal}`]);set('messageLog',[`diagnostic-message ${ordinal}`]);set('sentRequests',!b.sentRequests);set('sentEnd',!b.sentEnd);
  }
  if(profile==='move_cursor'||profile==='combined')set('lastMoveLine',ordinal%2?-1:0);
  if(profile==='startup_flag'||profile==='combined')set('deserialized',!b.deserialized);
  return changed;
}
function attachTransportAudit(e){
  const b=e.battle;let overwritten=false;
  const counts={move_writes:0,attribute_reads:0,retarget_reads:0,event_calls:0,max_backlog:0};
  const oldAdd=b.addMove,oldAttr=b.attrLastMove,oldTarget=b.retargetLastMove,oldEvent=b.singleEvent;
  // Own instrumentation methods are deliberately non-enumerable: the retained
  // key inventory and simulator serialization must continue to see actual state.
  const wrap=(name,value)=>Object.defineProperty(b,name,{value,writable:true,configurable:true,enumerable:false});
  wrap('addMove',function(...args){const result=oldAdd.apply(this,args);overwritten=true;counts.move_writes++;return result;});
  wrap('attrLastMove',function(...args){if(!overwritten)throw Error('Transport move cursor read before overwrite');counts.attribute_reads++;return oldAttr.apply(this,args);});
  wrap('retargetLastMove',function(...args){if(!overwritten)throw Error('Transport move cursor retarget before overwrite');counts.retarget_reads++;return oldTarget.apply(this,args);});
  wrap('singleEvent',function(...args){counts.event_calls++;counts.max_backlog=Math.max(counts.max_backlog,this.log.length-this.sentLogPos);return oldEvent.apply(this,args);});
  return {reset(){overwritten=false;for(const k of Object.keys(counts))counts[k]=0;},state(){return {...counts};}};
}
module.exports={domain,loadTransportDomain,guardTransport,transportState,perturbTransport,attachTransportAudit,profiles};
if(require.main===module){
  const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
  const cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8')),e=new ReferenceBattle(loadEngine(process.argv[2]),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
  fs.writeFileSync(process.argv[4],JSON.stringify(domain(e,cohort)));
}
