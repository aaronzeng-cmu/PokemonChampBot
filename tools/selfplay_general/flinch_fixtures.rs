// Isolated actual native move/action/residual transitions. No training DLL.
fn fl_core(v:&[u32],seed:[u32;4])->NativeBattle {unsafe{
    let pool=pb_new(1);assert_eq!(pb_reset(pool,0,DISPATCH_SETS.as_ptr(),[0,1,2,3,0,1,2,3].as_ptr(),77),0);let mut b=(&*pool).envs[0].clone().unwrap();pb_free(pool);
    let t=b.core.state.roster.active[v[0] as usize] as usize;
    b.core.state.roster.terrain=0;b.core.state.roster.terrain_turns=0;
    for (i,u) in [0,1,6,7].into_iter().enumerate(){let m=&mut b.core.state.roster.mons[u];m.hp=100;m.max_hp=100;m.ability=0;m.base_ability=0;m.item=0;m.status=0;m.status_turns=0;m.protect=0;m.stall_counter=0;m.stall_turn=0;m.stages=[0;7];m.stats[5]=if v[8]!=0{100}else{100+i as u32};}
    b.core.state.roster.mons[t].hp=v[4];b.core.state.roster.mons[t].status=v[5];b.core.state.roster.mons[t].status_turns=if v[5]==6{2}else{0};b.core.state.roster.mons[0].status=v[6];
    b.core.state.active_move_actions[0]=v[1];b.core.state.active_move_actions[t]=v[2];b.core.callbacks=CallbackState::new(&b.core.state.roster);
    if v[3]!=0{b.core.state.roster.mons[t].protect=1;b.core.callback_volatile(t,t,"protect",M_PROTECT);}
    if v[7]!=0{b.core.state.flinch[t]=1;b.core.callback_volatile(0,t,"flinch",M_FAKE_OUT);}
    b.core.cache_speed();b.core.journal.clear();b.core.history.clear();b.core.chance_trace.clear();b.core.inert_draws=0;b.core.state.draw_counter=0;b.queue_draws=0;b.residual_draws=0;b.core.gen5=Gen5Stream{enabled:true,seed,words:vec![]};b
}}
fn fl_arg(a:&JournalArg,secret:bool)->String{match a{
    JournalArg::Text(s)=>s.clone(),JournalArg::Pokemon(u,s)=>format!("p{}{}: r{}",u/6+1,s.map(|x|if x%2==0{"a"}else{"b"}).unwrap_or(""),u%6),
    JournalArg::Health(_,h,m,s)=>journal_health(secret,*h,*m,*s),JournalArg::Of(u,s)=>format!("[of] {}",fl_arg(&JournalArg::Pokemon(*u,*s),secret)),_=>panic!("unexpected fixture journal field"),
}}
fn fl_state(b:&NativeBattle,t:usize)->J {
    let c=&b.core;let p=c.mon(t);let mut lines=vec![];
    for e in &c.journal{if e.kind=="@blank"{lines.push(js("|"));continue;}
        let render=|secret|{let xs=e.fields.iter().map(|a|fl_arg(a,secret)).collect::<Vec<_>>();js(&format!("|{}{}",e.kind,if xs.is_empty(){String::new()}else{format!("|{}",xs.join("|"))}))};
        if let Some(side)=e.fields.iter().find_map(|a|if let JournalArg::Health(u,_,_,_)=a{Some(u/6+1)}else{None}){lines.push(js(&format!("|split|p{}",side)));lines.push(render(true));lines.push(render(false));}else{lines.push(render(true));}
    }
    let ps=p.moves.iter().position(|&m|m==M_PROTECT).unwrap();
    jo([("target_hp",ji(p.hp)),("target_status",js(status_name(p.status))),("source_status",js(status_name(c.mon(0).status))),("flinch",J::Bool(c.state.flinch[t]!=0)),("flinch_volatile",J::Bool(c.callbacks.mons[t].volatiles.contains_key("flinch"))),
        ("source_pp",ji(c.mon(0).pp[1])),("target_pp",ji(p.pp[ps])),("source_actions",ji(c.state.active_move_actions[0])),("target_actions",ji(c.state.active_move_actions[t])),("lines",ja(lines)),("words",ja(c.gen5.words.iter().copied().map(ji))),("cursor",ja(c.gen5.seed.map(ji)))])
}
fn fl_continue(b:&mut NativeBattle,v:&[u32]){let slot=v[0] as usize;let t=b.core.state.roster.active[slot] as usize;
    if b.core.mon(t).hp>0&&v[2]==0&&v[3]==0{let ps=b.core.mon(t).moves.iter().position(|&m|m==M_PROTECT).unwrap();b.core.move_action(slot,TurnChoice{slot:ps as u32,target:-((slot%2+1) as i32),flags:0},true).unwrap();b.core.jfaints();b.core.faint_cleanup();}
}
fn fl_run(v:&[u32],seed:[u32;4])->J{
    let mut b=fl_core(v,seed);let t=b.core.state.roster.active[v[0] as usize] as usize;assert_eq!(b.core.mon(0).moves[1],M_FAKE_OUT);
    b.core.move_action(0,TurnChoice{slot:1,target:(v[0]%2+1) as i32,flags:0},true).unwrap();b.core.jfaints();b.core.faint_cleanup();let first=fl_state(&b,t);let saved=b.clone();
    fl_continue(&mut b,v);let second=fl_state(&b,t);b.residual();let last=fl_state(&b,t);
    let mut restored=saved;fl_continue(&mut restored,v);restored.residual();assert_eq!(format!("{:?}",b),format!("{:?}",restored));ja([first,second,last])
}
#[cfg(not(test))]fn main(){use std::io::{self,BufRead};for line in io::stdin().lock().lines(){let line=line.unwrap();let xs=line.split(',').collect::<Vec<_>>();assert_eq!(xs.len(),14);let n=|i:usize|xs[i].parse::<u32>().unwrap();let v=(1..10).map(n).collect::<Vec<_>>();assert!([2,3].contains(&v[0])&&v[1]==0&&v[2]<=1&&v[3]<=1&&[1,100].contains(&v[4])&&[0,2,6].contains(&v[5])&&[0,2].contains(&v[6])&&v[7]<=1&&v[8]<=1);let seed=std::array::from_fn(|i|{let x=n(i+10);assert!(x<65536);x});println!("{}",jo([("id",js(xs[0])),("stages",fl_run(&v,seed))]).encode());}}
#[cfg(test)]mod flinch_transition_tests{use super::*;
    #[test]fn hit_is_visible_before_target_and_cleared_at_residual(){let v=fl_run(&[3,0,0,0,100,0,0,0,1],[1,2,3,4]);assert_eq!(v.arr()[0].get("flinch"),&J::Bool(true));assert_eq!(v.arr()[1].get("target_pp"),&v.arr()[0].get("target_pp").clone());assert_eq!(v.arr()[2].get("flinch"),&J::Bool(false));}
    #[test]fn already_acted_target_holds_flinch_until_residual(){let v=fl_run(&[3,0,1,0,100,0,0,0,1],[1,2,3,4]);assert_eq!(v.arr()[0],v.arr()[1]);assert_eq!(v.arr()[0].get("flinch"),&J::Bool(true));assert_eq!(v.arr()[2].get("flinch"),&J::Bool(false));}
    #[test]fn knockout_and_ghost_do_not_gain_flinch(){for (slot,hp) in [(3,1),(2,100)]{let v=fl_run(&[slot,0,0,0,hp,0,0,0,1],[1,2,3,4]);assert_eq!(v.arr()[0].get("flinch"),&J::Bool(false));}}
}
