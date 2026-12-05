"use strict";
// Own reference inspection; no native state or projected observation input.
function callbackMetadata(e,all){
  const b=e.battle,uid=p=>p?all.indexOf(p):null;
  function effect(v,kind){
    const allowed={ability:['id','target','effectOrder'],item:['id','target','effectOrder'],status:['id','target','effectOrder','source','startTime','time'],species:['id','effectOrder'],terrain:['id','effectOrder','source','sourceSlot','duration','target'],volatile:['id','name','target','effectOrder','source','sourceSlot','sourceEffect','duration','counter']}[kind];
    const result={};for(const [k,x] of Object.entries(v)){
      if(!allowed.includes(k))throw Error('Unsupported callback field '+kind+'.'+k);
      // Both absence and the exact current Field pass fieldEvent's state-location guard.
      // A Pokemon holder follows a different guard and must never be normalized away.
      if(kind==='terrain'&&k==='target'){if(x!==b.field)throw Error('Unsupported terrain handler holder');continue;}
      if(k==='target'||k==='source'){if(x&&uid(x)<0)throw Error('Unmapped callback Pokemon');result[k]=uid(x);}
      else if(k==='sourceEffect')result[k]=x.id;
      else {if(typeof x==='object'||typeof x==='function')throw Error('Unsupported callback value '+k);result[k]=x;}
    }return result;
  }
  const mons=all.map(p=>p?{started:!!p.isStarted,ability:effect(p.abilityState,'ability'),item:effect(p.itemState,'item'),status:effect(p.statusState,'status'),species:effect(p.speciesState,'species'),volatiles:Object.fromEntries(Object.entries(p.volatiles).map(([id,v])=>{if(!['protect','stall','flinch'].includes(id))throw Error('Unsupported callback volatile '+id);return [id,effect(v,'volatile')];}))}:null);
  const queue=b.queue.list.map(a=>{
    const allowed=['choice','pokemon','target','targetLoc','moveid','moveSlot','mega','megax','megay','side','move','order','fractionalPriority','originalTarget','priority','speed','sourceEffect','subOrder','effectOrder','zmove','maxMove','terastallize'];
    for(const k of Object.keys(a))if(!allowed.includes(k))throw Error('Unsupported queue field '+k);
    if(a.zmove||a.maxMove||a.terastallize||a.megax||a.megay||a.fractionalPriority||a.subOrder||a.effectOrder)throw Error('Unsupported queue mechanic/order');
    const kind={move:1,switch:2,megaEvo:3,runSwitch:4,residual:5,instaswitch:6}[a.choice];if(!kind)throw Error('Unsupported queue action '+a.choice);
    if(a.moveid&&a.moveid!==a.move.id)throw Error('Changed queued move');
    return {kind,order:a.order,uid:uid(a.pokemon),side:a.side?.n??null,move:a.move?.id??null,move_slot:a.moveSlot??null,
      original_target:uid(a.originalTarget),target_loc:a.targetLoc||0,mega:!!a.mega,fractional_priority:a.fractionalPriority||0,sub_order:a.subOrder||0,effect_order:a.effectOrder||0,
      source_effect:a.sourceEffect?.id??null,switch_target:uid(a.target),priority:a.priority||0,speed:a.speed||0};
  });
  return {schema:'native-callback-metadata-v1',effect_order:b.effectOrder,mons,terrain:effect(b.field.terrainState,'terrain'),queue,mid_turn:!!b.midTurn,residual_completed:!!e.__auditResidualCompleted};
}
function attachCallbackAudit(e){
  const b=e.battle,old=b.runAction;e.__auditResidualCompleted=false;
  b.runAction=function(a,...args){const result=old.call(this,a,...args);if(a.choice==='residual'&&!this.ended)e.__auditResidualCompleted=true;return result;};
}
module.exports={callbackMetadata,attachCallbackAudit};
