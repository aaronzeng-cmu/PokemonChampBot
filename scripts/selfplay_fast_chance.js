"use strict";
// Isolated distribution test of the pinned callback/PRNG, separate from named
// pathwise tests. This is not a full-game or strength benchmark.
const fs=require("fs"),{loadEngine}=require("./selfplay_reference_env");
const Sim=loadEngine(process.argv[2]),dex=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
const {PRNG}=require(require("path").join(process.argv[2],"dist/sim/prng"));
const recipe=JSON.parse(fs.readFileSync(process.argv[4],"utf8")),n=recipe.chance_validation.samples;
const b=new Sim.Battle({formatid:dex.format_id,seed:recipe.seeds.map(x=>x&65535)});
const stall=b.dex.conditions.get("stall"),prng=new PRNG(recipe.seeds.map(x=>x&65535));
const counts={};
for(const d of recipe.chance_validation.protect_denominators) {
  let successes=0;
  const context={effectState:{counter:d},debug(){},randomChance(a,b){return prng.randomChance(a,b);}};
  for(let i=0;i<n;i++)successes+=Number(stall.onStallMove.call(context,{volatiles:{stall:{}}}));
  counts[d]=successes;
}
let first=0;
for(let i=0;i<n;i++) {const pair=[{speed:1,order:0,priority:0,id:0},{speed:1,order:0,priority:0,id:1}];b.speedSort(pair);first+=Number(pair[0].id===0);}
process.stdout.write(JSON.stringify({samples:n,protect_counts:counts,tie_first_count:first,reference:"pinned onStallMove callback + native PRNG; native speedSort"})+"\n");
