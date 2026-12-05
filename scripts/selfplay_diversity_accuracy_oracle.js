"use strict";
// Isolated mechanic test: controlled stages/No Guard and explicit u32 words.
// These fixtures are never counted as complete-game stochastic samples.
const fs=require('fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
const Sim=loadEngine(process.argv[2]),cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:[cohort.teams[2].runtime,cohort.teams[1].runtime],seed:[1,2,3,4],information_mode:'cts'});
e.step(e.views().map((v,s)=>({decision_id:v.request.decision_id,order:(s?['r2','r4','r0','r5']:['r3','r0','r1','r2'])})));
const b=e.battle,source=b.sides[0].active[0],target=b.sides[1].active[0],originalAbility=target.ability;
const cases=JSON.parse(fs.readFileSync(process.argv[4],'utf8')),rows=[];
for(const row of cases){
 source.boosts.accuracy=row.accuracy_stage;target.boosts.evasion=row.evasion_stage;target.ability=row.force_hit?'noguard':originalAbility;
 const move=b.dex.getActiveMove('highhorsepower');b.log=['|move|p1a: r3|High Horsepower|p2a: r2'];b.sentLogPos=0;b.lastMoveLine=0;
 let draws=0;b.prng.rng.next=()=>{draws++;return row.draw;};
 const hit=b.actions.hitStepAccuracy([target],source,move)[0];rows.push({hit:+hit,draws_used:draws});
}
fs.writeFileSync(process.argv[5],JSON.stringify(rows)+'\n');
