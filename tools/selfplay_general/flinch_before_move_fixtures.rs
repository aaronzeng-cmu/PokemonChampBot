// Supplied legal-first-action contexts. All moves are actually attempted;
// a preexisting flinch/freeze stops them before PP. No runtime DLL is changed.
fn bf_env(u:usize,status:u32,time:u32,seed:[u32;4])->NativeBattle {unsafe{
    let bring=[u as u32,(u as u32+1)%6,(u as u32+2)%6,(u as u32+3)%6,0,1,2,3];let pool=pb_new(1);assert_eq!(pb_reset(pool,0,DISPATCH_SETS.as_ptr(),bring.as_ptr(),77),0);let mut b=(&*pool).envs[0].clone().unwrap();pb_free(pool);
    b.core.state.roster.terrain=0;b.core.state.roster.terrain_turns=0;
    for (i,id) in b.core.state.roster.active.into_iter().enumerate(){let p=&mut b.core.state.roster.mons[id as usize];p.hp=100;p.max_hp=100;p.ability=0;p.base_ability=0;p.item=0;p.status=0;p.status_turns=0;p.protect=0;p.stall_counter=0;p.stall_turn=0;p.stages=[0;7];p.stats[5]=100+i as u32;}
    b.core.state.roster.mons[u].status=status;b.core.state.roster.mons[u].status_turns=time;
    b.core.callbacks=CallbackState::new(&b.core.state.roster);b.core.state.flinch[u]=1;b.core.callback_volatile(u,u,"flinch",M_FAKE_OUT);b.core.cache_speed();b.core.history.clear();b.core.journal.clear();b.core.chance_trace.clear();b.core.inert_draws=0;b.core.state.draw_counter=0;b.core.gen5=Gen5Stream{enabled:true,seed,words:vec![]};b
}}
fn bf_arg(a:&JournalArg)->String{match a{
    JournalArg::Text(s)=>s.clone(),JournalArg::Pokemon(u,s)=>format!("p{}{}: r{}",u/6+1,s.map(|x|if x%2==0{"a"}else{"b"}).unwrap_or(""),u%6),
    JournalArg::Of(u,s)=>format!("[of] {}",bf_arg(&JournalArg::Pokemon(*u,*s))),_=>panic!("unexpected blocked fixture journal field"),
}}
fn bf_state(b:&NativeBattle,u:usize)->J {let c=&b.core;let p=c.mon(u);let lines=c.journal.iter().map(|e|js(&format!("|{}{}",e.kind,if e.fields.is_empty(){String::new()}else{format!("|{}",e.fields.iter().map(bf_arg).collect::<Vec<_>>().join("|"))}))).collect::<Vec<_>>();jo([
    ("hp",ji(p.hp)),("status",js(status_name(p.status))),("time",ji(p.status_turns)),("pp",ja(p.pp.map(ji))),("actions",ji(c.state.active_move_actions[u])),("flinch",J::Bool(c.state.flinch[u]!=0)),("volatile",J::Bool(c.callbacks.mons[u].volatiles.contains_key("flinch"))),("lines",ja(lines)),("words",ja(c.gen5.words.iter().copied().map(ji))),("cursor",ja(c.gen5.seed.map(ji)))])}
fn bf_run(u:usize,slot:u32,status:u32,time:u32,target:i32,seed:[u32;4])->J{
    let mut b=bf_env(u,status,time,seed);let saved=b.clone();let before=bf_state(&b,u);let choice=TurnChoice{slot,target,flags:0};b.core.move_action(0,choice,true).unwrap();let after=bf_state(&b,u);
    let mut clone=saved;clone.core.move_action(0,choice,true).unwrap();assert_eq!(b,clone);ja([before,after])
}
#[cfg(not(test))]fn main(){use std::io::{self,BufRead};for line in io::stdin().lock().lines(){let line=line.unwrap();let xs=line.split(',').collect::<Vec<_>>();assert_eq!(xs.len(),10);let n=|i:usize|xs[i].parse::<u32>().unwrap();let u=n(1) as usize;let slot=n(2);let status=n(3);let time=n(4);let target=xs[5].parse::<i32>().unwrap();let seed=std::array::from_fn(|i|n(i+6));assert!([(5,0),(2,3),(2,2),(4,0)].contains(&(u,slot))&&[0,2,6].contains(&status)&&time<=3&&[0,1].contains(&target)&&seed.iter().all(|&x|x<65536));println!("{}",jo([("id",js(xs[0])),("stages",bf_run(u,slot,status,time,target,seed))]).encode());}}
#[cfg(test)]mod before_move_flinch_tests {use super::*;
    #[test]fn flinch_blocks_self_defrost_without_pp_or_thaw_draw(){for (u,slot) in [(5,0),(2,3)]{let r=bf_run(u,slot,6,2,1,[1,2,3,4]);let before=&r.arr()[0];let after=&r.arr()[1];assert_eq!(after.get("status"),&js("frz"));assert_eq!(after.get("pp"),before.get("pp"));assert_eq!(after.get("words"),&ja([]));}}
    #[test]fn last_frozen_turn_cures_before_flinch_without_thaw_draw(){let r=bf_run(2,2,6,1,1,[1,2,3,4]);let after=&r.arr()[1];assert_eq!(after.get("status"),&js(""));assert_eq!(after.get("words"),&ja([]));assert_eq!(after.get("pp"),r.arr()[0].get("pp"));}
    #[test]fn flinch_preempts_paralysis_draw(){let r=bf_run(5,0,2,0,1,[1,2,3,4]);assert_eq!(r.arr()[1].get("words"),&ja([]));assert_eq!(r.arr()[1].get("status"),&js("par"));}
}
