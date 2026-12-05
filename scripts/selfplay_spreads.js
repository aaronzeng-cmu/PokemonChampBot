"use strict";
const crypto=require("crypto");
const stats=["hp","atk","def","spa","spd","spe"];
const id=x=>String(x||"").toLowerCase().replace(/[^a-z0-9]/g,"");
const stable=x=>Array.isArray(x)?x.map(stable):x&&typeof x==="object"?Object.fromEntries(Object.keys(x).sort().map(k=>[k,stable(x[k])])):x;
const hash=x=>crypto.createHash("sha256").update(JSON.stringify(stable(x))).digest("hex");
function role(set,dex,teamTrickRoom=false) {
  const moves=set.moves.map(m=>dex.moves.get(m));
  const physical=moves.filter(m=>m.category==="Physical").length;
  const special=moves.filter(m=>m.category==="Special").length;
  const base=dex.species.get(set.species).baseStats;
  const offense=physical>special?"physical":special>physical?"special":base.atk>=base.spa?"physical":"special";
  const support=physical+special<=1 || set.moves.map(id).includes("bodypress");
  const slow=set.moves.map(id).includes("trickroom") || ["brave","quiet","relaxed","sassy"].includes(id(set.nature)) || (teamTrickRoom&&base.spe<=60);
  return {offense,kind:support?"support":slow?"slow_attacker":"fast_attacker",speed_control:set.moves.map(id).filter(m=>["tailwind","trickroom","icywind","electroweb"].includes(m)).sort()};
}
function inferSpread(observed,set,donors,recipe,dex,totalBudget,teamTrickRoom=false) {
  if(recipe.version!=="role-points-v1" || recipe.donor_split!=="train") throw Error("Unsupported imputation/donor contract");
  if(donors.some(d=>d.split!=="train")) throw Error("Sealed donor access forbidden");
  if(recipe.donor_pool_sha256!==hash(donors)) throw Error("Donor pool hash mismatch");
  const max=recipe.max_points_per_stat;
  const fixed=observed.allocation_kind==="missing"?{}:observed.points||{};
  if(Object.keys(fixed).some(k=>!stats.includes(k)) || Object.values(fixed).some(v=>!Number.isInteger(v)||v<0||v>max)
      || Object.values(fixed).reduce((a,b)=>a+b,0)>totalBudget) throw Error("Invalid observed point constraints; conventional EV conversion is not supported");
  const r=role({...set,nature:observed.nature||""},dex,teamTrickRoom);
  const needPoints=observed.allocation_kind!=="complete", needNature=!observed.nature;
  if(!needPoints&&!needNature) return {status:"known",points:fixed,nature:observed.nature,imputation:null};
  const matches=donors.filter(d=>d.species===id(set.species)&&d.ability===id(set.ability)
    && (!dex.items.get(set.item).megaStone || d.item===id(set.item))
    && d.role.offense===r.offense&&d.role.kind===r.kind&&hash(d.role.speed_control)===hash(r.speed_control)
    && d.moves.filter(m=>set.moves.map(id).includes(m)).length>=recipe.orientation_move_overlap_min
    && Object.entries(fixed).every(([k,v])=>d.points[k]===v)
    && (!observed.nature || id(d.nature)===id(observed.nature)));
  matches.sort((a,b)=>b.moves.filter(m=>set.moves.map(id).includes(m)).length-a.moves.filter(m=>set.moves.map(id).includes(m)).length
    || hash([recipe.seed,set,a.semantic_set_id]).localeCompare(hash([recipe.seed,set,b.semantic_set_id])));
  const donor=matches[0];
  let nature=observed.nature || (donor?dex.natures.get(donor.nature).name:
    r.kind==="support"?"Bold":r.kind==="slow_attacker"?(r.offense==="physical"?"Brave":"Quiet"):(r.offense==="physical"?"Jolly":"Timid"));
  let points;
  if(!needPoints) points={...fixed};
  else if(donor) points={...donor.points};
  else {
    points=Object.fromEntries(stats.map(s=>[s,fixed[s]??0]));
    const attack=r.offense==="physical"?"atk":"spa";
    const order=r.kind==="support"?["hp","def","spd","spe",attack]:r.kind==="slow_attacker"?["hp",attack,"spd","def","spe"]:[attack,"spe","hp","spd","def"];
    const preferred=r.kind==="support"?{hp:max,def:Math.floor((totalBudget-max)/2),spd:totalBudget-max-Math.floor((totalBudget-max)/2)}:
      r.kind==="slow_attacker"?{hp:max,[attack]:max,spd:Math.max(0,totalBudget-2*max)}:{[attack]:max,spe:max,hp:Math.max(0,totalBudget-2*max)};
    let left=totalBudget-Object.values(points).reduce((a,b)=>a+b,0);
    for(const s of order) if(!(s in fixed)) {const n=Math.min(left,max,preferred[s]||0);points[s]=n;left-=n;}
    for(const s of [...order,...stats]) if(!(s in fixed)&&left>0) {const n=Math.min(left,max-points[s]);points[s]+=n;left-=n;}
    if(left) throw Error("Partial constraints cannot be completed within point limits");
  }
  return {status:"imputed",points,nature,imputation:{method:donor?"training_donor":"role_template",version:recipe.version,
    deterministic_seed:recipe.seed,donor_semantic_set_id:donor?.semantic_set_id||null,donor_pool_sha256:recipe.donor_pool_sha256,
    template_id:donor?null:`${r.kind}:${r.offense}`,role:r,observed,assumed_nature:needNature?nature:null,assumed_points:needPoints?points:null,
    stat_system:"champions_points",config_sha256:hash(recipe)}};
}
module.exports={role,inferSpread,hash};
