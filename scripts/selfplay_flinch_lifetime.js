"use strict";
// SUPPLIED clear-kernel contexts. No complete-game, RNG-frequency or admission credit.
const fs=require('node:fs'),{ReferenceBattle,loadEngine}=require('./selfplay_reference_env');
const build=JSON.parse(fs.readFileSync(process.argv[2])),rows=JSON.parse(fs.readFileSync(process.argv[3]));
const cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path)),Sim=loadEngine(build.engine_root);
const results=rows.map(row=>{
 const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'}),b=e.battle,p=b.sides[Math.floor(row.uid/6)].pokemon[row.uid%6];
 p.hp=row.operation==='faint'?0:100;p.maxhp=100;p.status=['','','par','','','','frz'][row.status];p.boosts=Object.fromEntries(['atk','def','spa','spd','spe','accuracy','evasion'].map(k=>[k,row.stage]));p.moveSlots.forEach((m,i)=>m.pp=i+1);p.activeMoveActions=5;
 p.volatiles={protect:{},stall:{counter:729},...(row.flinch?{flinch:{}}:{})};
 // Explicit isolated initial seed, never a supported-driver seed/entry claim.
 b.prng=new Sim.PRNG([1,2,3,4]);const words=[],next=b.prng.rng.next.bind(b.prng.rng);b.prng.rng.next=()=>{const w=next();words.push(w);return w;};
 const state=()=>({hp:p.hp,status:p.status,stages:Object.values(p.boosts),pp:p.moveSlots.map(m=>m.pp),actions:p.activeMoveActions,flinch:!!p.volatiles.flinch,flinch_volatile:!!p.volatiles.flinch,volatile_count:Object.keys(p.volatiles).length,protect:+!!p.volatiles.protect,stall:p.volatiles.stall?.counter||0,words:[...words],cursor:[...b.prng.rng.seed]});
 const stages=[state()];p.clearVolatile(row.operation==='switch');stages.push(state());b.destroy();return {id:row.id,stages};
});fs.writeFileSync(process.argv[4],JSON.stringify(results,null,2)+'\n',{flag:'wx'});
