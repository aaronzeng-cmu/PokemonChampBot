"use strict";
// ISOLATED PRIMITIVE FIXTURES: supplied words do not represent normal battle play.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const sha=s=>crypto.createHash('sha256').update(s).digest('hex');
const build=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
if(sha(fs.readFileSync(path.join(__dirname,'..','config/regulation.py')))!==build.artifacts['source/config/regulation.py'].sha256)throw Error('Current regulation source differs from law foundation');
const cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path,'utf8'));
const Sim=require(path.join(build.engine_root,'dist/sim')),dex=Sim.Dex.forFormat(cohort.format_id);
const stall=dex.conditions.get('stall'),protect=dex.moves.get('protect');
const bodies={random:Sim.PRNG.prototype.random.toString(),randomChance:Sim.PRNG.prototype.randomChance.toString(),stallStart:stall.onStart.toString(),stallRestart:stall.onRestart.toString(),stallMove:stall.onStallMove.toString(),protectTry:protect.onPrepareHit.toString()};
const inventory={format_id:cohort.format_id,counter_max:stall.counterMax,bodies,hashes:Object.fromEntries(Object.entries(bodies).map(([k,v])=>[k,sha(v)]))};
if(process.argv[3]==='--inventory'){
 fs.writeFileSync(process.argv[4],JSON.stringify(inventory,null,2)+'\n',{flag:'wx'});
}else{
 const data=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
 if(JSON.stringify(inventory)!==JSON.stringify(data.inventory))throw Error('Original selected source drift');
 let calls=0,sourceChecks=0,stallChecks=0;
 const rows=data.probes.map(r=>{
  const p=new Sim.PRNG([1,2,3,4]);p.rng.next=()=>{calls++;return r.word;};
  let before=calls;const range=p.random(r.from,r.from+r.width);if(calls-before!==1||range!==r.expected)throw Error('Original range mismatch');sourceChecks++;
  const chance=r.chance.map(c=>{before=calls;const actual=p.randomChance(c.numerator,r.width);if(calls-before!==1||actual!==c.expected)throw Error('Original chance mismatch');sourceChecks++;return actual;});
  let actualStall=null;
  if([3,9,27,81,243,729].includes(r.width)){
   const pokemon={volatiles:{stall:{counter:r.width}}},context={effectState:pokemon.volatiles.stall,debug(){},randomChance:p.randomChance.bind(p)};
   before=calls;const success=stall.onStallMove.call(context,pokemon);
   if(calls-before!==1||success!==r.chance[0].expected||!!pokemon.volatiles.stall!==success)throw Error('Original stall application mismatch');
   if(success){stall.onRestart.call({...context,effect:stall});if(context.effectState.counter!==Math.min(r.width*3,729)||context.effectState.duration!==2)throw Error('Stall restart mismatch');}
   actualStall={success,retained:!!pokemon.volatiles.stall,next_counter:success?context.effectState.counter:null};stallChecks++;
  }
  return {range,chance,stall:actualStall};
 });
 fs.writeFileSync(process.argv[4],JSON.stringify({schema:'isolated-integer-law-v1',rows,source_checks:sourceChecks,stall_checks:stallChecks,supplied_word_calls:calls,full_games:0,admission:false},null,2)+'\n',{flag:'wx'});
}
