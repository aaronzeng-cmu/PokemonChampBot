"use strict";
// Explicit SUPPLIED-WORD prefix analysis, not a normal game or reachability evidence.
// Constructor words run unchanged. Subsequent returned words are forced to zero
// solely to derive the all-success branch's positions. Normal witnesses use the
// separate closed, unpatched original oracle, never this program.
const fs=require('node:fs'),{ReferenceBattle,loadEngine}=require('./selfplay_reference_env');
const {pairs}=require('./selfplay_rare_protect_policy');
const [buildPath,output]=process.argv.slice(2),build=JSON.parse(fs.readFileSync(buildPath)),cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path));
const seed=[0x1234,0x5678,0x9abc,0xdef0],Sim=loadEngine(build.engine_root);
const e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed,information_mode:'cts'}),b=e.battle;
const A=0x5D588B656C078965n,C=0x269EC3n,M=(1n<<64n)-1n;
const pack=xs=>xs.reduce((a,x)=>(a<<16n)|BigInt(x),0n);let cursor=pack(seed),constructorWords=0;
while(cursor!==pack(b.prng.rng.seed)&&constructorWords<1024){cursor=(cursor*A+C)&M;constructorWords++;}
if(cursor!==pack(b.prng.rng.seed))throw Error('Constructor cursor outside bounded exact LCG');
let ordinal=constructorWords;const calls=[],next=b.prng.rng.next.bind(b.prng.rng),oldChance=b.randomChance;
b.prng.rng.next=function(){next();ordinal++;return 0;};
b.randomChance=function(n,d){const before=ordinal,result=oldChance.call(this,n,d);calls.push({turn:this.turn,numerator:n,denominator:d,ordinal:ordinal-1,words:ordinal-before,result});return result;};
const bring=[0,4,2,5,0,4,1,5];
if(!e.step(e.views().map((v,s)=>({decision_id:v.request.decision_id,order:bring.slice(4*s,4*s+4).map(i=>'r'+i)}))).accepted)throw Error('Entry');
const entryWords=ordinal-constructorWords,active=b.sides.flatMap(s=>s.active).map(p=>({name:p.set.name,species:p.species.id,speed:p.storedStats.spe,pp:p.moveSlots.map(m=>[m.id,m.pp])}));const turns=[];
for(let i=0;i<8;i++){
 const views=e.views(),start=ordinal,choices=views.map(v=>({decision_id:v.request.decision_id,codes:pairs(v,'rareprotect')[0]}));
 if(!e.step(choices).accepted)throw Error('Prefix choice');
 turns.push({turn:i+1,first_word:start,after_word:ordinal,counter:b.sides[0].active[0].volatiles.stall?.counter||0,protect_pp:b.sides[0].active[0].moveSlots.find(m=>m.id==='protect').pp,log:b.log.filter(s=>s.startsWith('|move|')).slice(-4)});
}
const result={schema:'supplied-word-protect-prefix-profile-v1',normal_games:0,frequency_samples:0,admission_games:0,seed,constructor_words:constructorWords,entry_words:entryWords,active,calls,turns,word_patch:'All post-constructor returned words zero; never used by normal comparator',build_sha256:require('node:crypto').createHash('sha256').update(fs.readFileSync(buildPath)).digest('hex')};
e.battle.destroy();fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n',{flag:'wx'});console.log(JSON.stringify(result));
