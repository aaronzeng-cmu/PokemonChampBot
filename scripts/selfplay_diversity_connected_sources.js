"use strict";
// Capture resolved callbacks and actual original methods, not guessed strings.
const fs=require('fs'),path=require('path');
const {loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
const {closure}=require('./selfplay_omission_state');
const build=JSON.parse(fs.readFileSync(process.argv[2])),cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path));
const e=new ReferenceBattle(loadEngine(build.engine_root),{format_id:cohort.format_id,teams:cohort.teams.slice(0,2).map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
const b=e.battle,c=closure(e,cohort),functions={};
// The old selected-callback inventory includes nested Tailwind Move callbacks;
// independently include the resolved Condition used by generic dispatch too.
for(const [name,v] of Object.entries(b.dex.conditions.get('tailwind')))if(typeof v==='function')c.functions.push({kind:'conditions',effect:'tailwind',path:name,body:v.toString()});
c.functions.sort((a,z)=>JSON.stringify([a.kind,a.effect,a.path]).localeCompare(JSON.stringify([z.kind,z.effect,z.path])));
const {PRNG,Gen5RNG}=require(path.join(build.engine_root,'dist/sim/prng'));
for(const [owner,obj,names] of [
 ['Battle',b,['constructor','setActiveMove','clearActiveMove','runAction','fieldEvent','endTurn','runEvent','singleEvent','speedSort','random','randomChance','sample','getRandomTarget','randomizer','start','setPlayer','makeRequest']],
 ['Actions',b.actions,['runMove','useMove','useMoveInner','trySpreadMoveHit','getDamage','hitStepAccuracy','secondaries','selfDrops','switchIn','runSwitch']],
 ['Queue',b.queue,['resolveAction','insertChoice','sort']],
 ['Side',b.sides[0],['constructor','chooseMove','chooseSwitch','clearChoice','addSideCondition','removeSideCondition']],
 ['Pokemon',b.sides[0].pokemon[0],['constructor','moveUsed','clearVolatile','addVolatile','getStat','getActionSpeed']],
 ['Dex',b.dex,['getActiveMove','deepClone']],
 ['PRNG',PRNG.prototype,['random','randomChance','sample','shuffle','clone','setSeed']],
 ['Gen5',Gen5RNG.prototype,['next','nextFrame','multiplyAdd']]])
 for(const n of names){if(typeof obj[n]!=='function')throw Error('Missing connected source '+owner+'.'+n);functions[owner+'.'+n]=obj[n].toString();}
const trapProbes={};for(const id of c.ids.species)for(const a of Object.values(b.dex.species.get(id).abilities)){
 const v=b.dex.abilities.get(a);trapProbes[v.id]=v.onFoeMaybeTrapPokemon?.toString()??null;
}
const definitions=Object.fromEntries(['tailwind','highhorsepower','hypervoice','protect'].map(id=>{const m=b.dex.moves.get(id);return [id,{id:m.id,type:m.type,category:m.category,accuracy:m.accuracy,flags:m.flags,sideCondition:m.sideCondition||null}];}));
fs.writeFileSync(process.argv[3],JSON.stringify({schema:'three-team-connected-source-capture-v1',closure:c,functions,trap_probes:trapProbes,definitions},null,2)+'\n',{flag:'wx'});b.destroy();
