"use strict";
// Trusted diagnostic fixture oracle. Deliberate stat/type/HP mutations below
// isolate primitives; these are NOT legal complete-game or admission evidence.
const fs = require("fs");
const {loadEngine, ReferenceBattle} = require("./selfplay_reference_env");
const Sim = loadEngine(process.argv[2]);
const cohort = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const dexIds = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));
const schedule = JSON.parse(fs.readFileSync(process.argv[5], "utf8"));
const e = new ReferenceBattle(Sim, {format_id: cohort.format_id,
  teams: cohort.teams.map(t => t.runtime), seed: [11, 12, 13, 14], information_mode: "cts"});
e.step(e.views().map(v => ({decision_id:v.request.decision_id,order:v.request.preview_orders[0]})));
const b = e.battle, ps = b.sides.flatMap(s => s.active);
const byId = kind => Object.fromEntries(dexIds[kind].map(row => [row.numeric_id, row.id]));
const moveIds = byId("moves"), typeIds = byId("types");
const statNames = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
const statuses = {brn: 1, par: 2, psn: 3, tox: 4, slp: 5, frz: 6};
const boosts = xs => Object.fromEntries(statNames.map((s,n) => [s,xs?.[n] || 0]));
const stages = p => statNames.map(s => p.boosts[s]);
const clean = () => {
  b.log = []; b.field.terrain = ""; b.field.weather = ""; b.field.pseudoWeather = {};
  b.event = null; b.effect = {id: ""}; b.activeMove = null; b.lastMove = null; b.lastMoveLine=-1;
  for (const side of b.sides) {
    side.sideConditions = {};
    for (const p of side.pokemon) {
      p.ability = ""; p.abilityState = {id: "", target: p}; p.item = ""; p.itemState = {id: "", target: p};
      p.volatiles = {}; p.status = ""; p.statusState = {id: "", target: p}; p.boosts = boosts();
      p.types = ["Normal"]; p.addedType = ""; p.terastallized = "";
      p.hp = p.maxhp = p.baseMaxhp = 999; p.fainted = false; p.faintQueued = false;
      p.moveHitData = {}; p.attackedBy = []; p.activeTurns = 0;
    }
  }
};
function tape(words) {
  let used = 0;
  // Exercise the pinned PRNG.random/sample/shuffle implementation with supplied
  // uniform words. This coupling isolates each rule from sequential RNG calls.
  b.prng.rng.next = () => {
    if (used >= words.length) throw Error("Unexpected reference RNG consumption");
    return words[used++];
  };
  return () => used;
}
function move(i) {return b.dex.getActiveMove(moveIds[i.move_id]);}
function typeNames(xs) {return xs.filter(Boolean).map(id => {
  const name = typeIds[id]; return name === "typeless" ? "???" : name[0].toUpperCase()+name.slice(1);
});}
function actual(i,f) {
  clean(); const s = ps[0], t = ps[2]; const fixture = f || {};
  const m = i.move_id ? move(i) : null;
  if (m) b.activeMove = m;
  return {s,t,m,fixture};
}
function run(row) {
  const i = row.input;
  if (row.kind === "order") {
    const used = tape(i.draws);
    const a = i.actions.slice(0,i.count).map(x => ({id:x.id, order:x.order, priority:x.priority,
      speed:x.speed, subOrder:x.sub_order, effectOrder:x.effect_order}));
    b.speedSort(a);
    return {ids: a.map(x => x.id).concat(Array(4-a.length).fill(0)), count:a.length, draws_used:used()};
  }
  if (row.kind === "targets") {
    clean(); const used=tape([i.draw]);
    const s=ps[i.source];
    ps.forEach((p,n) => {p.fainted=!i.alive[n]; p.hp=i.alive[n] ? 999 : 0;});
    const kind = schedule.targets[i.kind];
    // Pass the actual active Move through getTarget (which canonicalizes by id).
    // A controlled Dex lookup supplies ONLY the prepared target category.
    const m = b.dex.getActiveMove("flamethrower"); m.target=kind; m.tracksTarget=!!i.tracks_target;
    const oldGet=b.dex.moves.get;
    b.dex.moves.get=function(x){return x===m ? m : oldGet.call(this,x);};
    const origEvent=b.priorityEvent; let redirected=0;
    if (row.fixture?.real_redirect) {
      const r=ps[row.fixture.slot];
      if (row.fixture.real_redirect === "followme") r.addVolatile("followme");
      if (row.fixture.real_redirect === "lightningrod") {
        m.type="Electric"; r.setAbility("lightningrod");
      }
    }
    b.priorityEvent=function(event,...args) {
      if (event==="RedirectTarget") {
        const r=i.redirects.find(x=>x>=0);
        const result=row.fixture?.real_redirect ? origEvent.call(this,event,...args) : (r===undefined ? args[3] : ps[r]);
        redirected=+(result!==args[3]);return result;
      }
      return origEvent.call(this,event,...args);
    };
    try {
      const selected=b.getTarget(s,m,i.target_loc,i.original_target<0 ? undefined : ps[i.original_target]);
      if (!selected) return {slots:[-1,-1,-1,-1],count:0,spread:0,draws_used:used(),redirected:0};
      const result=s.getMoveTargets(m,selected).targets;
      const slots=result.map(p=>ps.indexOf(p));
      return {slots:slots.concat(Array(4-slots.length).fill(-1)),count:slots.length,
        spread:(["allAdjacentFoes","allAdjacent"].includes(kind)&&slots.length>1)?1:0,
        draws_used:used(),redirected};
    } finally {b.dex.moves.get=oldGet;b.priorityEvent=origEvent;}
  }
  const {s,t,m,fixture}=actual(i,row.fixture);
  if (row.kind==="critical") {
    const used=tape([i.word,0]);m.critRatio=i.ratio;
    b.actions.getDamage(s,t,m,true);
    return {critical:+t.getMoveHitData(m).crit,draws_used:used()-1};
  }
  if (row.kind==="damage") {
    const used=tape([Math.floor((i.roll+0.5)*2**32/16)]);
    s.types=typeNames(i.attacker_types);t.types=typeNames(i.defender_types);
    s.storedStats={atk:i.attack,def:i.attack,spa:i.attack,spd:i.attack,spe:100};
    t.storedStats={atk:i.defense,def:i.defense,spa:i.defense,spd:i.defense,spe:100};
    s.boosts=boosts([i.attack_stage,0,i.attack_stage]);t.boosts=boosts([0,i.defense_stage,0,i.defense_stage]);
    s.status=i.burn ? "brn" : "";s.level=i.level;m.willCrit=!!i.critical;m.spreadHit=!!i.spread;
    if (i.move_type) m.type=typeNames([i.move_type])[0];
    if (i.ignore_type_immunity) m.ignoreImmunity=true;
    // Low Kick reads getWeight() through the real callback.
    t.getWeight=() => i.weight_hg;
    if (fixture.item) s.setItem(fixture.item);
    if (fixture.defender_ability) t.setAbility(fixture.defender_ability);
    if (fixture.weather) b.field.setWeather(fixture.weather,s);
    const oldRun=b.runEvent, oldPriority=b.priorityEvent;
    if (!fixture.real_hooks) {
      const modifiers={BasePower:i.bp_modifier, ModifyAtk:i.attack_modifier, ModifySpA:i.attack_modifier,
        ModifyDef:i.defense_modifier, ModifySpD:i.defense_modifier, ModifySTAB:i.stab_modifier, ModifyDamage:i.final_modifier};
      b.runEvent=function(event,target,source,effect,value,...rest) {
        if (event==="Immunity" && i.effect_block) return false;
        if (event==="ModifySTAB" && modifiers[event]) return modifiers[event]/4096;
        if (modifiers[event]) return this.modify(value,modifiers[event]/4096);
        return oldRun.call(this,event,target,source,effect,value,...rest);
      };
      b.priorityEvent=function(event,...args) {
        if (event==="WeatherModifyDamage" && i.weather_modifier) return this.modify(args[3],i.weather_modifier/4096);
        return oldPriority.call(this,event,...args);
      };
      if (i.ignore_burn) {
        const oldHas=s.hasAbility.bind(s);
        s.hasAbility=x=>x==="guts" || oldHas(x);
      }
    }
    try {
      const d=b.actions.getDamage(s,t,m,true);
      if (d===false) return {damage:0,immune:1};
      if (typeof d!=="number") throw Error("Unexpected nonnumeric damage");
      if (used()!==1) throw Error("Damage primitive roll was not consumed exactly once");
      return {damage:d,immune:0,type_mod:t.getMoveHitData(m).typeMod};
    } finally {b.runEvent=oldRun;b.priorityEvent=oldPriority;delete s.hasAbility;}
  }
  if (row.kind==="accuracy") {
    let a=null;const used=tape([i.draw]);s.boosts.accuracy=i.accuracy_stage;t.boosts.evasion=i.evasion_stage;
    if (fixture.no_guard) s.setAbility("noguard");
    const oldRun=b.runEvent;
    b.runEvent=function(event,target,source,effect,value,...rest) {
      if (!fixture.no_guard && event==="ModifyAccuracy" && value!==true && i.pre_modifier) return this.modify(value,i.pre_modifier/4096);
      if (!fixture.no_guard && event==="Accuracy") {
        if (i.force_hit) {a=true;return true;}
        if (i.post_override) {a=i.post_accuracy;return i.post_accuracy;}
      }
      const result=oldRun.call(this,event,target,source,effect,value,...rest);
      if(event==="Accuracy") a=result;
      return result;
    };
    try {
      const hit=b.actions.hitStepAccuracy([t],s,m)[0];
      return {hit:+hit,draws_used:used(),...(a!==null&&a!==true ? {accuracy:a} : {})};
    } finally {b.runEvent=oldRun;}
  }
  if (row.kind==="effects") {
    const used=tape([i.draw,0]);s.boosts=boosts(i.self_stages);t.boosts=boosts(i.stages);
    if(i.blocked) return {stages:stages(t),self_stages:stages(s),status:0,flinch:0,triggered:0,draws_used:0};
    let triggered=0;
    if (i.secondary) {
      const sec=m.secondaries?.[0];
      if (sec) {triggered=+(Math.floor(i.draw*100/2**32)<(sec.chance??100));b.actions.secondaries([t],s,m,m);}
    } else {
      triggered=+(!!m.boosts || !!m.self?.boosts);
      if(m.boosts) b.boost(m.boosts,t,s,m);
      b.actions.selfDrops([t],s,m,m);
    }
    return {stages:stages(t),self_stages:stages(s),status:statuses[t.status]||0,
      flinch:+!!t.volatiles.flinch,triggered,draws_used:used()};
  }
  if(row.kind==="hp") {
    tape([]);s.hp=i.hp;s.maxhp=s.baseMaxhp=i.max_hp;
    let requested;
    if (i.healing) {
      requested=Math.round(i.max_hp*m.heal[0]/m.heal[1]);
      if (!i.blocked) b.heal(requested,s,s,m);
    } else {
      if (i.blocked) s.setAbility("rockhead");
      requested=b.actions.applyRecoilDamage(i.damage_dealt,m,s);
    }
    return {hp:s.hp,requested,actual:Math.abs(s.hp-i.hp)};
  }
  throw Error("Unknown kernel: "+row.kind);
}
const results=[];
for (const row of schedule.rows) {
  try {results.push({id:row.id,expected:run(row)});}
  catch(error){throw Error(`Fixture ${row.id}: ${error.stack}`);}
}
fs.writeFileSync(process.argv[6],JSON.stringify({schema:"prepared-mechanics-oracle-v1",fixture_mutations:true,
  complete_games:0,results})+"\n");
