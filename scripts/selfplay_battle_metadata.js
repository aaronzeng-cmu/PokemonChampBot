"use strict";
const fs=require('fs'),crypto=require('crypto'),{loadEngine}=require('./selfplay_reference_env');
const Sim=loadEngine(process.argv[2]),cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
const dex=Sim.Dex.forFormat(cohort.format_id),move=dex.moves.get('struggle');
const hash=f=>crypto.createHash('sha256').update(f.toString()).digest('hex');
if(move.basePower!==50||move.accuracy!==true||move.category!=='Physical'||move.target!=='randomNormal'||
   !move.flags.contact||!move.flags.protect||!move.struggleRecoil||!move.onModifyMove)throw Error('Unreviewed Struggle rules');
const mega=[];
for(const team of cohort.teams)for(const set of team.runtime){
  const species=dex.species.get(set.species),item=dex.items.get(set.item);
  const form=item.megaStone?.[species.name]||item.megaStone?.[species.baseSpecies];
  if(form){const target=dex.species.get(form),row={species:species.id,item:item.id,form:target.id,ability:Sim.toID(target.abilities['0']),stats:target.baseStats,types:target.types};
    if(!mega.some(x=>x.species===row.species&&x.item===row.item))mega.push(row);}
}
fs.writeFileSync(process.argv[4],JSON.stringify({schema:'native-lifecycle-metadata-v1',mega,
  struggle:{id:move.id,power:move.basePower,physical:true,always:true,target:move.target,contact:true,protect:true,
    recoil:'round(baseMaxhp/4), direct damage; unaffected by Rock Head',modify_move_sha256:hash(move.onModifyMove)}},null,2)+'\n');
