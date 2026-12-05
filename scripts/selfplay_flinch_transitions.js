"use strict";
// Isolated mutable contexts. Original engine functions and RNG returns unchanged.
const fs=require('node:fs'),{ReferenceBattle,loadEngine}=require('./selfplay_reference_env');
const build=JSON.parse(fs.readFileSync(process.argv[2],'utf8')),rows=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
const cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path,'utf8')),Sim=loadEngine(build.engine_root);
const results=rows.map(row=>{
 const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
 e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));
 const b=e.battle,p=b.sides[0].active[0],t=b.sides[1].active[row.target_slot%2];b.field.terrain='';b.field.terrainState={};
 for(const [i,q] of b.getAllActive().entries()){q.ability=q.baseAbility='';q.item='';q.status='';q.statusState={};q.hp=q.maxhp=100;q.storedStats.spe=row.ties?100:100+i;q.boosts={atk:0,def:0,spa:0,spd:0,spe:0,accuracy:0,evasion:0};q.volatiles={};}
 const status=s=>['','','par','','','','frz'][s]||'';
 p.status=status(row.source_status);p.statusState=p.status?{id:p.status,target:p}:{};t.hp=row.hp;t.status=status(row.target_status);t.statusState=t.status?{id:t.status,target:t,...(t.status==='frz'?{startTime:2,time:2}:{})}:{};
 p.activeMoveActions=row.user_actions;t.activeMoveActions=row.target_actions;b.updateSpeed();
 if(row.protected)t.addVolatile('protect',t,b.dex.moves.get('protect'));
 if(row.existing)t.addVolatile('flinch',p,b.dex.moves.get('fakeout'));
 b.queue.list=[{choice:'move',pokemon:b.sides[0].active[1],moveid:'protect',priority:4,speed:100}];b.log=[];b.prng=new Sim.PRNG(row.seed);const words=[],next=b.prng.rng.next.bind(b.prng.rng);b.prng.rng.next=()=>{const w=next();words.push(w);return w;};
 const state=()=>({target_hp:t.hp,target_status:t.status,source_status:p.status,flinch:!!t.volatiles.flinch,flinch_volatile:!!t.volatiles.flinch,source_pp:p.moveSlots.find(m=>m.id==='fakeout').pp,target_pp:t.moveSlots.find(m=>m.id==='protect').pp,source_actions:p.activeMoveActions,target_actions:t.activeMoveActions,lines:[...b.log],words:[...words],cursor:[...b.prng.rng.seed]});
 b.actions.runMove('fakeout',p,row.target_slot%2+1);const stages=[state()];
 if(t.hp>0&&!row.target_actions&&!row.protected)b.actions.runMove('protect',t,-(row.target_slot%2+1));stages.push(state());
 b.add('');b.clearActiveMove(true);b.updateSpeed();b.fieldEvent('Residual');b.add('upkeep');stages.push(state());b.destroy();return {id:row.id,stages};
});fs.writeFileSync(process.argv[4],JSON.stringify(results,null,2)+'\n',{flag:'wx'});
