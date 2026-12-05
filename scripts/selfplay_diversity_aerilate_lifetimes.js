"use strict";
// Isolated original callbacks and object lifetime tests; never natural samples.
const fs=require('fs'),assert=require('assert/strict');
const {loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
const {closure}=require('./selfplay_omission_state');
const build=JSON.parse(fs.readFileSync(process.argv[2])),cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path));
const e=new ReferenceBattle(loadEngine(build.engine_root),{format_id:cohort.format_id,teams:cohort.teams.slice(0,2).map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
const b=e.battle,a=b.dex.abilities.get('aerilate'),rows=[];
for(const id of closure(e,cohort).ids.moves){
 const definition=b.dex.moves.get(id),m=b.dex.getActiveMove(id),another=b.dex.getActiveMove(id);
 assert.notEqual(m,definition);assert.notEqual(m,another);assert.equal(b.dex.getActiveMove(m),m);
 assert.equal(Object.hasOwn(another,'typeChangerBoosted'),false);
 const context={effect:a,activeMove:m,chainModify:x=>x};
 a.onModifyType.call(context,m,{terastallized:false});
 const converted=definition.type==='Normal';
 assert.equal(m.type,converted?'Flying':definition.type);
 assert.equal(m.typeChangerBoosted,converted?a:undefined);
 const live=a.onBasePower.call(context,100,{}, {},m);
 assert.deepEqual(live,converted?[4915,4096]:undefined);
 // Same ID is not the original effect object. A non-vacuous negative control.
 m.typeChangerBoosted={id:'aerilate'};
 assert.equal(a.onBasePower.call(context,100,{}, {},m),undefined);
 const next=b.dex.getActiveMove(id);assert.equal(Object.hasOwn(next,'typeChangerBoosted'),false);
 assert.equal(next.type,definition.type);assert.equal(Object.hasOwn(definition,'typeChangerBoosted'),false);
 rows.push({id,converted,live_multiplier:live||null,history_marker_cannot_reach_new_copy:true,
  identity_negative_control:converted,already_active_move_is_reused:true});
}
assert(rows.some(r=>r.id==='hypervoice'&&r.converted&&r.identity_negative_control));
fs.writeFileSync(process.argv[3],JSON.stringify({schema:'isolated-aerilate-move-lifetime-v1',cases:rows.length,rows,
 natural_game_samples:0,admission:false,scope:'Original callback and object semantics, not a whole-game future-state theorem'},null,2)+'\n',{flag:'wx'});b.destroy();
