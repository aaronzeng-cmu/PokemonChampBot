"use strict";
const fs=require("fs");
const path=require("path");
const v=require("./selfplay_corpus_validator");
const {role,inferSpread,hash}=require("./selfplay_spreads");
const id=x=>String(x||"").toLowerCase().replace(/[^a-z0-9]/g,"");
const clone=x=>JSON.parse(JSON.stringify(x));
const stats=["hp","atk","def","spa","spd","spe"];
function normalizeSpecies(label,dex) {
  const aliases={"Basculegion [Male]":"Basculegion","Basculegion [Female]":"Basculegion-F","Indeedee [Male]":"Indeedee","Indeedee [Female]":"Indeedee-F",
    "Meowstic [Male]":"Meowstic","Meowstic [Female]":"Meowstic-F","Sinistcha [Unremarkable Form]":"Sinistcha","Sinistcha [Masterpiece Form]":"Sinistcha-Masterpiece"};
  let resolved=aliases[label]||label;
  const match=label.match(/^(.+) \[(Alolan|Galarian|Hisuian) Form\]$/);
  if(match) resolved=match[1]+"-"+{Alolan:"Alola",Galarian:"Galar",Hisuian:"Hisui"}[match[2]];
  const species=dex.species.get(resolved);
  if(!species.exists) throw Error(`Unresolved species/form: ${label}`);
  return species;
}
function prepare(c,Sim,formatId) {
  try {
    if(c.stat_system!=="champions_points") throw Error("Conventional EV conversion is not supported");
    const dex=Sim.Dex.forFormat(formatId), validator=new Sim.TeamValidator(formatId);
    const blocks=c.original_paste.trim().split(/\r?\n\s*\r?\n/), parsed=Sim.Teams.import(c.original_paste);
    if(!parsed||parsed.length!==6||blocks.length!==6) throw Error("Six explicit complete members required");
    const conversions=[],observed=[];
    const sets=parsed.map((raw,i)=>{
      const lines=blocks[i].split(/\r?\n/).map(l=>l.trim()), set=clone(raw);
      if(!lines[0].includes("@") || !lines.some(l=>/^Ability:\s*\S/.test(l)) || !set.moves.length) throw Error(`Set ${i}: incomplete item/ability/moves`);
      let label=set.species;
      if(!dex.species.get(label).exists) {
        label=lines[0].split("@")[0].trim().replace(/\s+\((M|F)\)$/i,"");
        const nickname=label.match(/\(([^)]+)\)$/); if(nickname) label=nickname[1];
      }
      let species=normalizeSpecies(label,dex);
      if(species.name!==set.species) conversions.push({field:"species",pokemon:set.species,pokepaste_value:set.species,metavgc_value:species.name,reason:"explicit form spelling"});
      const item=dex.items.get(set.item);
      if(!item.exists) throw Error(`Set ${i}: unrecognized item`);
      const transitions=typeof item.megaStone==="object"?Object.entries(item.megaStone||{}):[[item.megaEvolves,item.megaStone]];
      const transition=transitions.find(([base,mega])=>id(mega)===species.id);
      if(species.isMega) {
        if(!transition) throw Error(`Set ${i}: Mega form has no matching held-item transition`);
        const base=dex.species.get(transition[0]);
        for(let j=conversions.length-1;j>=0;j--) if(conversions[j].field==="species"&&conversions[j].pokemon===raw.species) conversions.splice(j,1);
        conversions.push({field:"species",pokemon:raw.species,pokepaste_value:raw.species,metavgc_value:base.name,reason:"engine held-item Mega-to-base transition"});
        const validAbilities=Object.values(base.abilities);
        if(!validAbilities.map(id).includes(id(set.ability))) {
          if(!Object.values(species.abilities).map(id).includes(id(set.ability))) throw Error(`Set ${i}: source ability conflicts with both Mega and base form`);
          const published=(c.secondary_records||[]).flatMap(r=>r.pokemon||[]).filter(m=>id(m.item)===item.id&&m.baseAbility&&validAbilities.map(id).includes(id(m.baseAbility)));
          const choices=[...new Set(published.map(m=>m.baseAbility))];
          const ability=choices.length===1?choices[0]:validAbilities.length===1?validAbilities[0]:null;
          if(!ability) throw Error(`Set ${i}: pre-Mega ability ambiguous; composition is not imputed`);
          conversions.push({field:"ability",pokemon:raw.species,pokepaste_value:set.ability,metavgc_value:ability,reason:choices.length===1?"published pre-Mega ability":"unique engine pre-Mega ability"});
          set.ability=ability;
        }
        species=base;
      }
      set.species=species.name; set.name=species.name;
      const natureLines=lines.filter(l=>/ Nature$/.test(l));
      if(natureLines.length>1) throw Error(`Set ${i}: duplicate natures`);
      let nature=natureLines.length?natureLines[0].slice(0,-7).trim():null;
      if(nature==="Naïve") {conversions.push({field:"nature",pokemon:raw.species,pokepaste_value:nature,metavgc_value:"Naive",reason:"explicit accented nature spelling"});nature="Naive";}
      if(nature&&!dex.natures.get(nature).exists) throw Error(`Set ${i}: unknown nature`);
      const evLines=lines.filter(l=>/^EVs:/i.test(l));
      if(evLines.length>1) throw Error(`Set ${i}: duplicate point lines`);
      let points=null,kind="missing",pointSource="absent";
      if(evLines.length) {
        const tokens=evLines[0].slice(4).trim().split("/"),seen=new Set(); points=Object.fromEntries(stats.map(s=>[s,0]));
        for(const token of tokens) {
          const m=token.trim().match(/^(\d+)\s+(HP|Atk|Def|SpA|SpD|Spe)$/i);
          if(!m||seen.has(id(m[2]))) throw Error(`Set ${i}: invalid/duplicate point token`);
          const key=id(m[2]); seen.add(key);points[key]=Number(m[1]);
        }
        kind="complete";pointSource="public_paste";
      }
      const secondary=(c.secondary_records||[]).flatMap(r=>r.pokemon||[]).find(m=>{
        try {
          let sp=normalizeSpecies(m.name||m.species,dex);
          const tr=transitions.find(([base,mega])=>id(mega)===sp.id);
          if(tr) sp=dex.species.get(tr[0]);
          return sp.id===species.id&&id(m.item)===item.id&&hash((m.moves||[]).map(id).sort())===hash(set.moves.map(id).sort());
        } catch { return false; }
      });
      if(!points && secondary?.evs && typeof secondary.evs==="object") {
        points=Object.fromEntries(stats.map(s=>[s,secondary.evs[s]??0]));kind="complete";pointSource="source_reported_unverified_aggregator";
      }
      if(!nature&&secondary?.nature) nature=secondary.nature;
      if(points && (Object.values(points).some(n=>!Number.isInteger(n)||n<0||n>32)
          || Object.values(points).reduce((a,b)=>a+b,0)>validator.ruleTable.evLimit))
        throw Error(`Set ${i}: incompatible allocation; conventional EV conversion is not supported`);
      observed.push({species:species.id,item:item.id,ability:id(set.ability),moves:set.moves.map(id).sort(),nature,
        points,allocation_kind:kind,point_source:pointSource,original_header:lines[0]});
      // Structural validation uses a neutral temporary value; observed nature is kept separately.
      set.evs=Object.fromEntries(stats.map(s=>[s,0]));set.nature="Docile";
      return set;
    });
    const before=clone(sets), errors=validator.validateTeam(sets)||[];
    if(errors.length) throw Error(errors.join("; "));
    for(let i=0;i<6;i++) for(const key of ["species","ability","item","moves","ivs"])
      if(hash(before[i][key]??null)!==hash(sets[i][key]??null)) throw Error(`Set ${i}: validator changed ${key} after explicit normalization`);
    const compact=sets.map(s=>({species:dex.species.get(s.species).id,item:id(s.item),ability:id(s.ability),moves:s.moves.map(id).sort()}));
    return {candidate_id:c.candidate_id,passed:true,sets:compact.map(s=>({...s,core_id:hash(s)})),
      semantic_team_id:hash([compact.map(hash).sort(),observed]),packed_composition:Sim.Teams.pack(sets),observed_members:observed,
      normalizations:conversions,sources:c.sources,tags:[],base_team_id:hash(compact.map(hash).sort())};
  } catch(e) {return {candidate_id:c.candidate_id,passed:false,problems:[String(e.message)]};}
}
function finish(c,prepared,donors,recipe,Sim,formatId) {
  try {
    const dex=Sim.Dex.forFormat(formatId), validator=new Sim.TeamValidator(formatId), sets=Sim.Teams.unpack(prepared.packed_composition);
    const teamTR=sets.some(s=>s.moves.map(id).includes("trickroom"));
    const inferred=sets.map((set,i)=>inferSpread(prepared.observed_members[i],set,donors,recipe,dex,validator.ruleTable.evLimit,teamTR));
    for(let i=0;i<6;i++) {sets[i].evs=inferred[i].points;sets[i].nature=inferred[i].nature;}
    const checked=v.validateCandidate({...c,paste:v.exportExplicit(sets,Sim),
      provenance:c.sources.map(s=>({...s,source:{...s.source,normalizations:prepared.normalizations}})),
      assumption_context:{observed_members:prepared.observed_members,sets:Sim.Teams.unpack(prepared.packed_composition),donors,recipe,team_trick_room:teamTR},
      inferred_spreads:inferred},Sim,formatId);
    return {...checked,base_team_id:prepared.base_team_id,normalizations:prepared.normalizations,observed_members:prepared.observed_members};
  } catch(e) {return {candidate_id:c.candidate_id,passed:false,problems:[String(e.message)]};}
}
function main() {
  const Sim=require(path.join(path.resolve(process.argv[2]),"dist/sim"));
  const input=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
  if(Sim.Dex.forFormat(input.format_id).currentMod!=="champions") throw Error("Champions point contract required");
  const start=performance.now();
  const results=input.phase==="validate_prior"?input.candidates.map(c=>v.validateCandidate(c,Sim,input.format_id)):
    input.phase==="prepare"?input.candidates.map(c=>prepare(c,Sim,input.format_id)):
    input.candidates.map(c=>finish(c,input.prepared.find(p=>p.candidate_id===c.candidate_id),input.donors,input.imputation,Sim,input.format_id));
  process.stdout.write(JSON.stringify({results,elapsed_ms:performance.now()-start}));
}
if(require.main===module) main();
module.exports={prepare,finish,normalizeSpecies,role};
