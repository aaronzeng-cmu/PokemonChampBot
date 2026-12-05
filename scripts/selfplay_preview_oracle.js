"use strict";
// Fresh reference preview DTOs, independent JS actors and all scheduled choices.
const fs=require("fs"),{loadEngine,ReferenceBattle}=require("./selfplay_reference_env");
const {project}=require("./selfplay_general_observation");
const Sim=loadEngine(process.argv[2]),cohort=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
const dex=JSON.parse(fs.readFileSync(process.argv[4],"utf8")),schedule=JSON.parse(fs.readFileSync(process.argv[5],"utf8"));
function entry(e){
  const b=e.battle,all=e.rosters.flatMap((xs,s)=>xs.map(r=>b.sides[s].pokemon.find(p=>p.set.name===r.id)||null));
  return {turn:b.turn,phase:b.requestState,revision:e.revisions,active:b.sides.flatMap(s=>s.active).map(p=>all.indexOf(p)),
    brought:b.sides.map(s=>s.pokemon.map(p=>all.indexOf(p))),terrain:b.field.terrain==="grassyterrain"?1:0,
    terrain_turns:b.field.terrainState.duration||0,stages:all.map(p=>p?Object.values(p.boosts):null)};
}
const results=schedule.previews.map(row=>{
  const teams=row.teams.map((n,s)=>row.permutations[s].map(i=>cohort.teams[n].runtime[i]));
  const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams,seed:row.construction_seed,information_mode:row.mode});
  const views=e.views(),snapshot=e.snapshot(),seed=e.battle.prng.rng.seed;
  // Count the actual constructor's consumption against the pinned PRNG, not
  // an assumed gender count; fail if another constructor draw enters scope.
  const rng=new Sim.PRNG(row.construction_seed);let draws=0;
  while(JSON.stringify(rng.rng.seed)!==JSON.stringify(seed)&&draws<=24){rng.random();draws++;}
  if(draws>24)throw Error('Unexpected reference constructor RNG consumption');
  const construction={construction_rng:seed,genders:e.battle.sides.flatMap(s=>s.pokemon).map(p=>({"":0,M:1,F:2,N:0}[p.gender])),gender_draws:draws};
  const selections=[];
  for(const orders of row.selections){
    e.restore(snapshot);
    const choices=orders.map(order=>({decision_id:"0",order:order.map(n=>"r"+n)}));
    const result=e.step(choices);if(!result.accepted)throw Error('Reference preview correction');
    selections.push({entry:entry(e),rewards:result.rewards});
  }
  return {id:row.id,views,actors:views.map(v=>project(v,dex)),construction,selections};
});
fs.writeFileSync(process.argv[6],JSON.stringify(results)+"\n");
