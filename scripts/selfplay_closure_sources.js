"use strict";
// Read resolved original definitions and functions; no battle/PRNG mutation.
const fs=require('node:fs'),path=require('node:path'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
const {closure}=require('./selfplay_omission_state');
const build=JSON.parse(fs.readFileSync(process.argv[2])),cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path));
const Sim=loadEngine(build.engine_root),e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'}),b=e.battle,d=b.dex;
const c=closure(e,cohort),moves={};
for(const id of c.ids.moves){const m=d.moves.get(id);moves[id]={id,priority:m.priority,target:m.target,category:m.category,defrost:!!m.flags.defrost,selfSwitch:m.selfSwitch||false,forceSwitch:!!m.forceSwitch,secondaryFlinch:(m.secondaries||[]).filter(s=>s.volatileStatus==='flinch').map(s=>s.chance),beforeTurn:!!m.beforeTurnCallback,beforeMove:!!m.beforeMoveCallback,multihit:m.multihit||1,multiaccuracy:!!m.multiaccuracy,ohko:!!m.ohko};}
const conditions=Object.fromEntries(['frz','flinch','par'].map(id=>{const x=d.conditions.get(id);return [id,{priority:x.onBeforeMovePriority||0,duration:x.duration||0,beforeMove:x.onBeforeMove.toString()}];}));
const {PRNG,Gen5RNG}=require(path.join(build.engine_root,'dist/sim/prng'));
const functions={};
for(const [owner,obj,names] of [
 ['Battle',b,['random','randomChance','sample','fieldEvent','runAction','makeRequest','faintMessages','checkFainted','endTurn','speedSort','eachEvent','getRandomTarget','randomizer']],
 ['Actions',b.actions,['runMove','switchIn','secondaries','moveHit','runSwitch']],
 ['Queue',b.queue,['resolveAction','insertChoice','sort']],
 ['Side',b.sides[0],['chooseMove','chooseSwitch']],
 ['Pokemon',b.sides[0].pokemon[0],['addVolatile','removeVolatile','clearVolatile']],
 ['PRNG',PRNG.prototype,['random','randomChance','sample','shuffle','clone','setSeed']],
 ['Gen5',Gen5RNG.prototype,['next','nextFrame','multiplyAdd']]]){
 for(const name of names){if(typeof obj[name]!=='function')throw Error('Missing original closure function '+owner+'.'+name);functions[owner+'.'+name]=obj[name].toString();}
}
const result={schema:'connected-original-source-capture-v1',closure:c,moves,conditions,functions,constructor_seed:[1,2,3,4],preview_cursor:[...b.prng.rng.seed],normal_games:0,admission:false};
b.destroy();fs.writeFileSync(process.argv[3],JSON.stringify(result,null,2)+'\n',{flag:'wx'});
