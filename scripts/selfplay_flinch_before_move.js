"use strict";
// Supplied transient state; actual original runMove and word values unchanged.
const fs=require('node:fs'),{ReferenceBattle,loadEngine}=require('./selfplay_reference_env');
const build=JSON.parse(fs.readFileSync(process.argv[2])),rows=JSON.parse(fs.readFileSync(process.argv[3])),cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path)),Sim=loadEngine(build.engine_root);
const out=rows.map(r=>{
 const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
 const bring=[r.uid,(r.uid+1)%6,(r.uid+2)%6,(r.uid+3)%6,0,1,2,3];e.step(e.views().map((v,s)=>({decision_id:v.request.decision_id,order:bring.slice(s*4,s*4+4).map(n=>'r'+n)})));
 const b=e.battle,p=b.sides[0].active[0];b.field.terrain='';b.field.terrainState={};
 for(const [i,q] of b.getAllActive().entries()){q.hp=q.maxhp=100;q.ability=q.baseAbility='';q.item='';q.status='';q.statusState={};q.boosts={atk:0,def:0,spa:0,spd:0,spe:0,accuracy:0,evasion:0};q.volatiles={};q.storedStats.spe=100+i;}
 p.status=r.status;p.statusState=r.status?{id:r.status,target:p,...(r.status==='frz'?{time:r.time,startTime:r.time}:{})}:{};p.activeMoveActions=0;p.addVolatile('flinch',p,b.dex.moves.get('fakeout'));b.updateSpeed();b.log=[];
 b.queue.list=[{choice:'move',pokemon:b.sides[1].active[0],moveid:'protect',priority:4,speed:102}];b.prng=new Sim.PRNG(r.seed);const words=[],next=b.prng.rng.next.bind(b.prng.rng);b.prng.rng.next=()=>{const w=next();words.push(w);return w;};
 const state=()=>({hp:p.hp,status:p.status,time:p.statusState.time||0,pp:p.moveSlots.map(m=>m.pp),actions:p.activeMoveActions,flinch:!!p.volatiles.flinch,volatile:!!p.volatiles.flinch,lines:[...b.log],words:[...words],cursor:[...b.prng.rng.seed]});
 const stages=[state()];if(p.moveSlots[r.move_slot].id!==r.move)throw Error('Wrong source move');b.actions.runMove(r.move,p,r.target);stages.push(state());b.destroy();return {id:r.id,stages};
});fs.writeFileSync(process.argv[4],JSON.stringify(out,null,2)+'\n',{flag:'wx'});
