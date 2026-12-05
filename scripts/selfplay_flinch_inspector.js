"use strict";
// Fixed read-only evaluations at pinned original source locations. No mechanic patch.
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url'),inspector=require('node:inspector');
function attach(e,engine,position){
 const session=new inspector.Session();session.connect();let error=null,pending=null,closed=false;const events=[],points=[];
 const post=(method,params={})=>{let done=false,value,failure;session.post(method,params,(err,data)=>{done=true;failure=err;value=data;});if(!done)throw Error('Flinch inspector asynchronous response');if(failure)throw failure;return value;};
 post('Debugger.enable');
 const snap=(frame,b,p,s,m,before)=>{
  const expression=`(()=>{const b=${b},p=${p},s=${s};return {kind:${JSON.stringify(before?'apply':'')},turn:b.turn,cursor:[...b.prng.rng.seed],move:${m},source:s.side.n*6+Number(s.set.name.slice(1)),after:{uid:p.side.n*6+Number(p.set.name.slice(1)),hp:p.hp,status:p.status,actions:p.activeMoveActions,pp:p.moveSlots.map(x=>x.pp),flinch:!!p.volatiles.flinch,volatile:!!p.volatiles.flinch}}})()`;
  const r=post('Debugger.evaluateOnCallFrame',{callFrameId:frame.callFrameId,expression,returnByValue:true,throwOnSideEffect:true});
  if(r.exceptionDetails||!r.result?.value)throw Error('Flinch inspector evaluation rejected: '+JSON.stringify(r.exceptionDetails));return {...r.result.value,position:position()};
 };
 const point=(file,needle,kind,condition)=>{
  const full=path.join(engine,file),lines=fs.readFileSync(full,'utf8').split('\n'),hits=lines.flatMap((s,i)=>s.includes(needle)?[i]:[]);
  if(hits.length!==1)throw Error('Flinch inspector source point drift: '+needle);
  const line=hits[0],r=post('Debugger.setBreakpointByUrl',{url:pathToFileURL(full).href,lineNumber:line,columnNumber:lines[line].indexOf(needle),condition});
  if(r.locations.length!==1||r.locations[0].lineNumber!==line)throw Error('Flinch inspector unresolved point');points.push({id:r.breakpointId,kind,file,line:line+1,column:r.locations[0].columnNumber});
 };
 session.on('Debugger.paused',({params})=>{
  try{
   const frame=params.callFrames[0],point=points.find(x=>params.hitBreakpoints.includes(x.id));
   if(pending){
    if(point||frame.functionName!=='secondaries')throw Error('Flinch inspector unexpected application continuation');
    const after=snap(frame,'this.battle','target','source','move.id',true);
    if(after.after.uid!==pending.after.uid||after.source!==pending.source||after.move!==pending.move||after.position!==pending.position||JSON.stringify(after.cursor)!==JSON.stringify(pending.cursor))throw Error('Flinch inspector application identity/cursor changed');
    events.push({...after,before:pending.after});pending=null;
   }else if(point?.kind==='apply'){
    pending=snap(frame,'this.battle','target','source','move.id',true);
    if(pending.move!=='fakeout')throw Error('Unsupported native flinch mechanic');
    post('Debugger.stepOver');return;
   }else if(point?.kind==='block')events.push({...snap(frame,'this','pokemon','pokemon','this.activeMove.id',false),kind:'block',before:null});
   else if(point?.kind==='expire')events.push({...snap(frame,'this.battle','this','this','""',false),kind:'expire',before:null});
   else throw Error('Flinch inspector unexpected pause');
  }catch(err){error=String(err);pending=null;}
  finally{if(!pending)post('Debugger.resume');}
 });
 point('dist/sim/battle-actions.js','this.moveHit(target, source, move, secondary, true, isSelf);','apply','secondary.volatileStatus === "flinch"');
 point('dist/data/conditions.js','this.runEvent("Flinch", pokemon);','block');
 point('dist/sim/pokemon.js','if (linkedPokemon) {','expire','status.id === "flinch"');
 return {
  drain(){if(error||pending)throw Error(error||'Flinch inspector unfinished application');return events.splice(0);},
  points:points.map(({id,...row})=>row),
  close(){if(closed)throw Error('Flinch inspector double close');for(const p of points)post('Debugger.removeBreakpoint',{breakpointId:p.id});post('Debugger.disable');session.disconnect();closed=true;if(error||pending)throw Error(error||'Flinch inspector pending close');}
 };
}
module.exports={attach};
