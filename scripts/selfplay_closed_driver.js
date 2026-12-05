"use strict";
// Direct Node calls must pass the same closed domain before simulator require/construction.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const ROOT=path.resolve(__dirname,'..'),fail=m=>{throw Error('Closed driver '+m);};
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const same=(a,b)=>path.resolve(a).toLowerCase()===path.resolve(b).toLowerCase();
const inside=(p,root)=>{const rel=path.relative(root,path.resolve(p));return rel!==''&&!rel.startsWith('..')&&!path.isAbsolute(rel);};
function keys(o,names){return o&&Object.getPrototypeOf(o)===Object.prototype&&Object.keys(o).sort().join('|')===[...names].sort().join('|');}
const ROW=['id','chance_mode','seed','construction_seed','teams','permutations','bring','mode','cap','mechanics_policy'],TOP=['schema','origin','design_sha256','games','admission'];
const integer=(x,a,b)=>Number.isSafeInteger(x)&&x>=a&&x<=b;
function validate(schedule,c,designSha){
 if(c.schema!=='closed-gen5-driver-v1'||c.admission!==false||c.complete_supported_domain_contract!==false||c.maximum_cases!==10000||c.maximum_boundaries_per_case!==1000||c.policies.join('|')!=='uniform|ice|protect|focus|freeze'||[...c.row_keys].sort().join('|')!==[...ROW].sort().join('|')||[...c.schedule_keys].sort().join('|')!==[...TOP].sort().join('|'))fail('specification');
 if(!keys(schedule,TOP)||schedule.schema!==c.schedule_schema||schedule.admission!==false||typeof schedule.origin!=='string'||!/[\x20-\x7e]{1,512}/.test(schedule.origin)||schedule.origin.length>512||[...schedule.origin].some(x=>x.charCodeAt(0)<32||x.charCodeAt(0)>126)||schedule.design_sha256!==designSha||!Array.isArray(schedule.games)||schedule.games.length<1||schedule.games.length>c.maximum_cases)fail('schedule');
 const seen=new Set();for(const r of schedule.games){
  if(!keys(r,ROW)||r.chance_mode!=='gen5'||!['cts','ots'].includes(r.mode)||!c.policies.includes(r.mechanics_policy)||typeof r.id!=='string'||!/^[a-z0-9][a-z0-9-]{0,79}$/.test(r.id)||seen.has(r.id))fail('row');seen.add(r.id);
  if(!integer(r.seed,0,2**32-1)||!integer(r.cap,1,c.maximum_boundaries_per_case)||!Array.isArray(r.construction_seed)||r.construction_seed.length!==4||!r.construction_seed.every(x=>integer(x,0,65535)))fail('seed/cap');
  if(!Array.isArray(r.teams)||r.teams.length!==2||!r.teams.every(x=>integer(x,0,1))||!Array.isArray(r.permutations)||r.permutations.length!==2||!r.permutations.every(xs=>Array.isArray(xs)&&xs.length===6&&xs.every(x=>integer(x,0,5))&&new Set(xs).size===6)||!Array.isArray(r.bring)||r.bring.length!==8||!r.bring.every(x=>integer(x,0,5))||[0,4].some(i=>new Set(r.bring.slice(i,i+4)).size!==4))fail('rosters');
 }return schedule;
}
function walk(root){if(!fs.existsSync(root))return [];const out=[];for(const entry of fs.readdirSync(root,{withFileTypes:true})){const p=path.join(root,entry.name);if(entry.isDirectory())out.push(...walk(p));else if(fs.statSync(p).isFile())out.push(p);}return out;}
function preflight(argv=process.argv){
 if(argv.length!==9)fail('argv');
 const c=JSON.parse(fs.readFileSync(path.join(ROOT,'config/selfplay/closed_driver.json'),'utf8'));
 const text=fs.readFileSync(argv[5],'utf8').replace(/\r\n/g,'\n'),schedule=JSON.parse(text);
 // Canonical producer output rules out duplicate keys, float spelling and trailing data.
 if(text!==JSON.stringify(schedule,null,2)+'\n')fail('noncanonical schedule');
 validate(schedule,c,hash(path.join(ROOT,'config/selfplay/effects_statistics.json')));
 if(hash(argv[8])!==c.foundation_build_sha256)fail('native build');
 const b=JSON.parse(fs.readFileSync(argv[8],'utf8'));
 if(!same(argv[2],b.engine_root)||!same(argv[3],b.artifacts['cohort.json'].path)||!same(argv[4],b.artifacts['dex.json'].path)||!same(argv[7],b.history_certificate.path)||b.gen5_extension!=='native-continuous-gen5-v1'||b.native_training_teams_admitted!==0||b.complete_supported_domain_contract!==false)fail('input binding');
 for(const name of ['cohort.json','dex.json'])if(hash(b.artifacts[name].path)!==b.artifacts[name].sha256)fail('metadata');
 if(hash(argv[7])!==b.history_certificate.sha256||hash(path.join(ROOT,'config/regulation.py'))!==b.artifacts['source/config/regulation.py'].sha256)fail('certificate/regulation');
 if(!inside(argv[6],path.join(ROOT,'tmp'))||fs.existsSync(argv[6]))fail('fresh output');
 if(hash(b.engine.manifest_path)!==b.engine.manifest_sha256)fail('engine manifest');
 const m=JSON.parse(fs.readFileSync(b.engine.manifest_path,'utf8')),engine=path.resolve(argv[2]);
 if(!same(engine,m.runtime_tree.root))fail('engine root');
 const candidates=new Set();const add=p=>{if(fs.existsSync(p)&&fs.statSync(p).isFile())candidates.add(path.resolve(p).toLowerCase());};
 for(const scope of ['sim','data','lib','config','dist'])for(const p of walk(path.join(engine,scope)))add(p);
 for(const name of ['package.json','package-lock.json','tsconfig.json','build','tools/build-utils.js'])add(path.join(engine,name));
 for(const name of m.loaded_modules){if(!inside(name,engine))fail('foreign module');add(name);const parts=path.relative(engine,name).split(path.sep);if(parts[0]==='node_modules'){const n=parts[1].startsWith('@')?3:2;for(const p of walk(path.join(engine,...parts.slice(0,n))))add(p);}}
 const recorded=m.runtime_tree.files;
 if(candidates.size!==recorded.length)fail('engine inventory size');
 for(const row of recorded){const p=path.resolve(engine,row.path);if(!inside(fs.realpathSync(p),engine)||!candidates.has(p.toLowerCase())||hash(p)!==row.sha256)fail('engine file');}
 return {cases:schedule.games.length,build_sha256:c.foundation_build_sha256,engine_files:recorded.length};
}
module.exports={preflight,validate};
