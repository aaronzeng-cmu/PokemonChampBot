"use strict";
// Independent simulator inspection; native projections are never inputs here.
const {closure,hash,stable}=require('./selfplay_omission_state');
function domain(e,cohort){
  const c=closure(e,cohort),d=e.battle.dex,abilities=new Set();
  // endTurn probes alternative species abilities even when not currently held.
  for(const species of c.ids.species)for(const a of Object.values(d.species.get(species).abilities))abilities.add(d.abilities.get(a).id);
  return {closure:c,closure_sha256:hash(c),trap_probes:[...abilities].sort().map(id=>({id,callback:d.abilities.get(id).onFoeMaybeTrapPokemon?.toString()??null}))};
}
function loadControlDomain(e,cohort,build){
  const fs=require('node:fs'),expected=JSON.parse(fs.readFileSync(build.artifacts['control-domain.json'].path,'utf8')),actual=domain(e,cohort);
  if(hash(actual)!==hash(expected)||build.diagnostic_extension!=='native-control-v1')throw Error('Unsupported control closure');
  return actual;
}
function flag(p){if(p.switchFlag===false)return 0;if(p.switchFlag===true)return 1;if(p.switchFlag==='partingshot')return 2;throw Error('Unsupported control switch flag');}
function guardControl(e,all){
  const b=e.battle;
  if(b.gen<7||b.gameType!=='doubles'||b.activePerHalf!==2||b.supportCancel!==true||b.eventDepth!==0||b.events!==null||b.faintQueue.length)throw Error('Unsupported control boundary/event protocol');
  if(stable(b.effect)!==stable({id:''})||stable(b.effectState)!==stable({id:'',effectOrder:0})||stable(b.event)!==stable({id:''})||b.activeMove!==null||b.activePokemon!==null||b.activeTarget!==null)throw Error('Unsupported control active context');
  if(b.speedOrder.length!==4||[...b.speedOrder].sort().join(',')!=='0,1,2,3')throw Error('Unsupported control entry order');
  for(const p of all){if(!p)continue;
    if(p.trapped!==false||p.maybeTrapped!==false||p.maybeDisabled!==false||p.subFainted!==null||p.formeRegression!==false||p.illusion!==null||p.transformed!==false)throw Error('Unsupported control Pokemon constant');
    flag(p);if(typeof p.skipBeforeSwitchOutEventFlag!=='boolean')throw Error('Unsupported control switch event flag');
    if(!p.side.active.includes(p)&&!p.fainted&&(p.switchFlag!==false||p.skipBeforeSwitchOutEventFlag!==false))throw Error('Unsupported control living reserve flag');
  }
  if(!b.ended)for(const s of b.sides){
    if(s.choice.cantUndo!==false)throw Error('Unsupported control committed/undo choice');
    if(!s.requestState&&(s.choice.actions.length||s.choice.switchIns.size||s.choice.forcedSwitchesLeft||s.choice.forcedPassesLeft))throw Error('Unsupported control waiting choice');
  }
  return true;
}
function controlState(e,all,ids){
  guardControl(e,all);const b=e.battle;
  return {schema:'native-control-v1',mons:all.map(p=>{
    if(!p)return null;const deadBench=!p.side.active.includes(p)&&p.fainted;
    return {switch_flag:deadBench?null:flag(p),skip_before_switch_out:deadBench?null:p.skipBeforeSwitchOutEventFlag,
      faint_queued:p.faintQueued,fainted:p.fainted,active:p.isActive,started:p.isStarted,
      active_turns:p.activeTurns,active_move_actions:p.activeMoveActions,last_move:p.lastMove?ids.moves[p.lastMove.id]:0};
  }),sides:b.sides.map(s=>({requires_action:!!s.requestState})),request_state:b.requestState,turn:b.turn,started:b.started,ended:b.ended,mid_turn:b.midTurn,
    winner:b.ended?(b.winner==='p1'?0:b.winner==='p2'?1:2):-1};
}
const profiles=['switch_history','global_history','entry_order','choice_reset','combined'];
function perturbControl(e,all,profile,ordinal){
  if(!profiles.includes(profile))throw Error('Unknown control witness profile');
  const groups=profile==='combined'?profiles.slice(0,-1):[profile],b=e.battle;let changed=0;
  const set=(o,k,v)=>{if((v&&typeof v==='object')||(o[k]&&typeof o[k]==='object')||stable(o[k])!==stable(v))changed++;o[k]=v;};
  for(const g of groups){
    if(g==='switch_history')for(const p of all){if(!p)continue;
      set(p,'newlySwitched',!p.newlySwitched);set(p,'previouslySwitchedIn',ordinal%2?0:91);set(p,'draggedIn',ordinal%2?null:42);
      if(!p.side.active.includes(p)&&p.fainted){set(p,'switchFlag',!p.switchFlag);set(p,'skipBeforeSwitchOutEventFlag',!p.skipBeforeSwitchOutEventFlag);}
    }
    if(g==='global_history'){
      set(b,'lastMove',ordinal%2?null:b.dex.getActiveMove('struggle'));set(b,'lastSuccessfulMoveThisTurn',ordinal%2?null:'struggle');set(b,'quickClawRoll',!b.quickClawRoll);
      for(const s of b.sides){set(s,'lastMove',ordinal%2?null:b.dex.getActiveMove('protect'));set(s,'lastEnemyMove',ordinal%2?null:b.dex.getActiveMove('struggle'));}
    }
    if(g==='entry_order')set(b,'speedOrder',[...b.speedOrder].reverse());
    // choose reads cantUndo before clearChoice: preserve that guarded flag.
    // Waiting-side actions are committed directly and are never perturbed.
    if(g==='choice_reset'&&!b.ended)for(const s of b.sides)if(s.requestState){
      set(s.choice,'actions',[{choice:'pass'}]);set(s.choice,'forcedSwitchesLeft',97);set(s.choice,'forcedPassesLeft',83);
      set(s.choice,'switchIns',new Set([3]));set(s.choice,'mega',true);set(s.choice,'error','counterfactual reset witness');
    }
  }return changed;
}
module.exports={domain,loadControlDomain,guardControl,controlState,perturbControl,profiles};
if(require.main===module){
  const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./selfplay_reference_env');
  const cohort=JSON.parse(fs.readFileSync(process.argv[3],'utf8')),e=new ReferenceBattle(loadEngine(process.argv[2]),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
  fs.writeFileSync(process.argv[4],JSON.stringify(domain(e,cohort)));
}
