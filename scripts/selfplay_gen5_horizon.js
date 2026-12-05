"use strict";
// Streaming full-game adapter: no accumulation of quadratic journal prefixes.
// The actual source facade, all existing guards and legal menus stay in use.
const fs=require('fs'),path=require('path'),Module=require('module');
let source=fs.readFileSync(path.join(__dirname,'selfplay_gen5_oracle.js'),'utf8').replace(/\r\n/g,'\n');
const edits=[
 ['      const random=word(row.seed,n,11+s,0)/2**32;',`      const pairs=r.legal_pairs.filter(cs=>cs.every((code,slot)=>r.slots[slot].find(a=>a.code===code)?.kind==='switch'));
      if(!pairs.length)throw Error('No legal all-switch horizon continuation');
      return {decision_id:r.decision_id,codes:pairs[0]};
      const random=word(row.seed,n,11+s,0)/2**32;`],
 ['  transportAudit.reset();construction.enter(e);\n  e.step(',"  horizonEmit(row,'preview',-1,preview);\n  transportAudit.reset();construction.enter(e);\n  e.step("],
 ['  for(let n=0;n<row.cap&&!b.ended;n++){',"  horizonEmit(row,'initial',-1,initial);\n  for(let n=0;n<row.cap&&!b.ended;n++){"],
 ['    boundaries.push({gen5:',"    horizonEmit(row,'boundary',n,{gen5:"],
 ['  if(loggingDomain)closeLogging(e);if(dependenciesDomain)closeDependencies(e);',"  horizonEnd(row,{complete:b.ended,turn:b.turn,winner:b.winner||null,final:loggingState(e),audit:loggingAudit(e)});\n  if(loggingDomain)closeLogging(e);if(dependenciesDomain)closeDependencies(e);"]
];
for(const [a,b] of edits){if(source.split(a).length!==2)throw Error('Horizon source anchor changed: '+a);source=source.replace(a,b);}
source=source.slice(0,source.indexOf('// Stream complete independent games'));
source+=`
const horizonOutput=fs.openSync(process.argv[6],'wx');
const horizonHash=require('./selfplay_omission_state').hash;
function horizonEmit(row,stage,n,frame){
 const values={stream:frame.gen5,chance_state:frame.chance.state};for(const k of ['dependencies','queue','forward','payload','constructor','transport'])if(frame[k])values[k]=frame[k].state;
 for(const k of ['control','retention','callbacks','future','components','journals'])if(frame[k])values[k]=k==='control'?frame[k].state:frame[k];
 // Actor context remains the existing lossless base64 byte encoding. Expanding
 // a growing journal to millions of JSON byte numbers adds no evidence.
 values.views=frame.views;values.actors=frame.actors;
 const hashes=Object.fromEntries(Object.entries(values).map(([k,v])=>[k,horizonHash(v)]));
 const log=frame.logging.state;
 fs.writeSync(horizonOutput,JSON.stringify({id:row.id,stage,n,hashes,state:frame.state,choices:frame.choices,rewards:frame.rewards,
  chance:frame.trace?.filter(t=>t.channel!==undefined).map(({channel,occurrence,word})=>({channel,occurrence,word})),
  logging:{fingerprint:horizonHash(log),lines:log.lines.length,sent_log_pos:log.sent_log_pos,audit:frame.logging.audit}})+'\\n');
}
function horizonEnd(row,data){fs.writeSync(horizonOutput,JSON.stringify({id:row.id,stage:'end',...data})+'\\n');}
try{for(const row of schedule.games)run(row);}finally{fs.closeSync(horizonOutput);}
`;
if(process.env.SELFPLAY_HORIZON_EDITS)fs.writeFileSync(process.env.SELFPLAY_HORIZON_EDITS,JSON.stringify(edits));
const filename=path.join(__dirname,'gen5_horizon_virtual.js'),mod=new Module(filename,module);mod.filename=filename;mod.paths=Module._nodeModulePaths(__dirname);mod._compile(source,filename);
