// Supplied clear-kernel contexts, not complete battles or natural samples.
fn life_env(u:usize,flinch:bool,status:u32,faint:bool,stage:i32)->NativeBattle {unsafe{
    let pool=pb_new(1);assert_eq!(pb_reset(pool,0,DISPATCH_SETS.as_ptr(),[0,1,2,3,0,1,2,3].as_ptr(),77),0);
    let mut b=(&*pool).envs[0].clone().unwrap();pb_free(pool);
    let p=&mut b.core.state.roster.mons[u];p.hp=if faint{0}else{100};p.max_hp=100;p.status=status;p.stages=[stage;7];p.pp=[1,2,3,4];p.protect=1;p.stall_counter=729;p.stall_turn=2;
    b.core.state.active_move_actions[u]=5;b.core.state.flinch[u]=flinch as u32;
    let v=&mut b.core.callbacks.mons[u].volatiles;v.clear();v.insert("protect".into(),J::Null);v.insert("stall".into(),J::Null);if flinch{v.insert("flinch".into(),J::Null);}
    b.core.gen5=Gen5Stream{enabled:true,seed:[1,2,3,4],words:vec![]};b
}}
fn life_state(b:&NativeBattle,u:usize)->J {let c=&b.core;let p=c.mon(u);jo([
    ("hp",ji(p.hp)),("status",js(status_name(p.status))),("stages",ja(p.stages.map(|v|J::Int(v as i64)))),("pp",ja(p.pp.map(ji))),("actions",ji(c.state.active_move_actions[u])),
    ("flinch",J::Bool(c.state.flinch[u]!=0)),("flinch_volatile",J::Bool(c.callbacks.mons[u].volatiles.contains_key("flinch"))),("volatile_count",ji(c.callbacks.mons[u].volatiles.len() as u32)),("protect",ji(p.protect)),("stall",ji(p.stall_counter)),("words",ja(c.gen5.words.iter().copied().map(ji))),("cursor",ja(c.gen5.seed.map(ji)))])}
fn life_clear(b:&mut NativeBattle,u:usize,faint:bool){if faint{b.core.faint_cleanup();}else{b.clear_out(u);}}
fn life_run(u:usize,flinch:bool,status:u32,faint:bool,stage:i32)->J{
    let mut b=life_env(u,flinch,status,faint,stage);let before=life_state(&b,u);let saved=b.clone();life_clear(&mut b,u,faint);let after=life_state(&b,u);
    let mut restored=saved;life_clear(&mut restored,u,faint);assert_eq!(b,restored);ja([before,after])
}
#[cfg(not(test))]fn main(){use std::io::{self,BufRead};for line in io::stdin().lock().lines(){let line=line.unwrap();let xs=line.split(',').collect::<Vec<_>>();assert_eq!(xs.len(),6);
    let u=xs[1].parse::<usize>().unwrap();let f=xs[2].parse::<u32>().unwrap();let s=xs[3].parse::<u32>().unwrap();let k=xs[4].parse::<u32>().unwrap();let stage=xs[5].parse::<i32>().unwrap();assert!(u<12&&f<=1&&[0,2,6].contains(&s)&&k<=1&&[-6,6].contains(&stage));
    println!("{}",jo([("id",js(xs[0])),("stages",life_run(u,f!=0,s,k!=0,stage))]).encode());}}
#[cfg(test)]mod flinch_lifetime_tests {use super::*;
    #[test]fn both_clear_kernels_remove_flinch_without_words(){for faint in [false,true]{let result=life_run(0,true,2,faint,6);let after=&result.arr()[1];assert_eq!(after.get("flinch"),&J::Bool(false));assert_eq!(after.get("volatile_count"),&ji(0));assert_eq!(after.get("words"),&ja([]));assert_eq!(after.get("pp"),&ja([1,2,3,4].map(ji)));assert_eq!(after.get("status"),&js("par"));}}
    #[test]fn faint_cleanup_leaves_living_flinch_for_residual(){let mut b=life_env(0,true,0,false,-6);let old=b.core.state;b.core.faint_cleanup();assert_eq!(b.core.state,old);assert!(b.core.callbacks.mons[0].volatiles.contains_key("flinch"));}
}
