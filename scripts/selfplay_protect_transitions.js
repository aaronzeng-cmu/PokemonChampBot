"use strict";
// ISOLATED MUTABLE UNIT CONTEXTS. Never used by normal driver or proc samples.
const fs=require('node:fs'),{ReferenceBattle,loadEngine}=require('./selfplay_reference_env');
const build=JSON.parse(fs.readFileSync(process.argv[2],'utf8')),rows=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
const cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path,'utf8')),Sim=loadEngine(build.engine_root);
const results=rows.map(row=>{
 const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
 const entry=e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));if(!entry.accepted)throw Error('Fixture entry');
 const b=e.battle,p=b.sides[0].active[0];
 b.field.terrain='';b.field.terrainState={};
 for(const [i,q] of b.getAllActive().entries()){
  q.ability='';q.item='';q.status='';q.statusState={};q.hp=q.maxhp=100;q.storedStats.spe=row.ties?100:100+i;q.boosts={atk:0,def:0,spa:0,spd:0,spe:0,accuracy:0,evasion:0};q.volatiles={};
 }
 if(row.status===2){p.status='par';p.statusState={id:'par',target:p};}
 b.updateSpeed();
 if(row.counter){p.addVolatile('stall',p,b.dex.moves.get('protect'));p.volatiles.stall.counter=row.counter;p.volatiles.stall.duration=row.duration;}
 b.queue.list=row.will_act?[{choice:'move',pokemon:b.sides[1].active[0],moveid:'protect',priority:4,speed:100}]:[];
 b.log=[];b.prng=new Sim.PRNG(row.seed);const words=[],next=b.prng.rng.next.bind(b.prng.rng);
 b.prng.rng.next=()=>{const word=next();words.push(word);return word;};
 const state=()=>({counter:p.volatiles.stall?.counter||0,duration:p.volatiles.stall?.duration||0,stall:!!p.volatiles.stall,protect:!!p.volatiles.protect,pp:p.moveSlots.find(m=>m.id==='protect').pp,active_move_actions:p.activeMoveActions,lines:[...b.log],words:[...words],cursor:[...b.prng.rng.seed]});
 b.actions.runMove('protect',p,-1);const stages=[state()];
 for(let i=0;i<2;i++){b.add('');b.clearActiveMove(true);b.updateSpeed();b.fieldEvent('Residual');b.add('upkeep');stages.push(state());}
 b.destroy();return {id:row.id,stages};
});
fs.writeFileSync(process.argv[4],JSON.stringify(results,null,2)+'\n',{flag:'wx'});
