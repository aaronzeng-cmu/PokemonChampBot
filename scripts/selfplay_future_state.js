"use strict";
// Independent pinned-simulator state inspection. No native projection input.
function futureExtension(e,all,ids,counters){
  const b=e.battle,stats=['hp','atk','def','spa','spd','spe'];
  const mons=all.map(p=>{
    if(!p)return null;
    const volatiles=Object.entries(p.volatiles).sort(([a],[z])=>a.localeCompare(z)).map(([id,v])=>{
      if(!['flinch','protect','stall'].includes(id))throw Error('Unsupported future volatile '+id);
      return {id,duration:v.duration||0,counter:id==='stall'?v.counter:0};
    });
    if(p.transformed||p.illusion||p.trapped||p.maybeTrapped||(p.faintQueued&&!p.fainted))throw Error('Unsupported future Pokemon state '+JSON.stringify({name:p.set.name,transformed:p.transformed,illusion:p.illusion,trapped:p.trapped,maybeTrapped:p.maybeTrapped,faintQueued:p.faintQueued,fainted:p.fainted}));
    return {cached_speed:p.speed,active:!!p.isActive,started:!!p.isStarted,fainted:!!p.fainted,
      gender:p.gender,level:p.level,nature:ids.natures[p.set.nature.toLowerCase()],original_item:ids.items[p.set.item.toLowerCase().replace(/[^a-z0-9]/g,'')]||0,
      points:stats.map(k=>p.set.evs[k]),ivs:stats.map(k=>p.set.ivs[k]),moves:p.moveSlots.map(m=>ids.moves[m.id]),volatiles};
  });
  if(Object.keys(b.field.pseudoWeather).length||b.sides.some(s=>Object.keys(s.sideConditions).length)||b.field.weather)throw Error('Unsupported future field/side state');
  const reset=!b.ended&&b.requestState==='move';
  return {schema:'native-future-extension-v1',mons,
    terrain:{id:b.field.terrain==='grassyterrain'?1:0,duration:b.field.terrainState.duration||0,source:b.field.terrain?all.indexOf(b.field.terrainState.source):-1},
    weather:0,weather_duration:0,next_commit_resets_chance:reset,continuation_counters:[7,8,9,10].map(k=>reset?0:counters[k]),reward_delivered:e.rewardDelivered};
}
module.exports={futureExtension};
