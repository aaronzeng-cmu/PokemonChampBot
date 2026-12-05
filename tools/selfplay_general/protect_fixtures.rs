// ISOLATED UNIT RUNNER. Linked with exact immutable native sources; no library
// build or ordinary-facade mutation route is added. Normal games/admission = 0.
fn pt_core(counter:u32,duration:u32,status:u32,ties:bool,seed:[u32;4])->NativeBattle {unsafe{
    let p=pb_new(1);assert_eq!(pb_reset(p,0,DISPATCH_SETS.as_ptr(),[0,1,2,3,0,1,2,3].as_ptr(),77),0);
    let mut b=(&*p).envs[0].clone().unwrap();pb_free(p);
    b.core.state.roster.terrain=0;b.core.state.roster.terrain_turns=0;
    for (i,u) in [0,1,6,7].into_iter().enumerate(){let m=&mut b.core.state.roster.mons[u];
        m.hp=100;m.max_hp=100;m.ability=0;m.item=0;m.status=if u==0{status}else{0};m.protect=0;m.stall_counter=0;m.stall_turn=0;
        m.stats[5]=if ties{100}else{100+i as u32};m.stages=[0;7];
    }
    b.core.callbacks=CallbackState::new(&b.core.state.roster);
    if counter>0 {b.core.callback_volatile(0,0,"stall",M_PROTECT);b.core.state.roster.mons[0].stall_counter=counter;b.core.state.roster.mons[0].stall_turn=duration;}
    assert_eq!(b.core.mon(0).moves[3],M_PROTECT);
    b.core.cache_speed();b.core.journal.clear();b.core.history.clear();b.core.chance_trace.clear();b.core.inert_draws=0;b.core.state.draw_counter=0;
    b.queue_draws=0;b.residual_draws=0;b.core.gen5=Gen5Stream{enabled:true,seed,words:vec![]};b
}}
fn pt_state(b:&NativeBattle)->J {
    let c=&b.core;let p=c.mon(0);
    let lines=c.journal.iter().map(|e|{
        if e.kind=="@blank"{return js("|");}
        let fields=e.fields.iter().map(|a|match a {
            JournalArg::Text(s)=>s.clone(),JournalArg::Pokemon(u,s)=>format!("p{}{}: r{}",u/6+1,if s.unwrap()%2==0{'a'}else{'b'},u%6),
            _=>panic!("unexpected isolated journal field"),
        }).collect::<Vec<_>>();js(&format!("|{}{}",e.kind,if fields.is_empty(){String::new()}else{format!("|{}",fields.join("|"))}))
    });
    jo([("counter",ji(p.stall_counter)),("duration",ji(p.stall_turn)),("stall",J::Bool(c.callbacks.mons[0].volatiles.contains_key("stall"))),
        ("protect",J::Bool(p.protect!=0)),("pp",ji(p.pp[3])),("active_move_actions",ji(c.state.active_move_actions[0])),
        ("lines",ja(lines)),("words",ja(c.gen5.words.iter().copied().map(ji))),("cursor",ja(c.gen5.seed.map(ji)))])
}
fn pt_run(counter:u32,duration:u32,status:u32,ties:bool,will:bool,seed:[u32;4])->J {
    let mut b=pt_core(counter,duration,status,ties,seed);
    b.core.move_action(0,TurnChoice{slot:3,target:-1,flags:0},will).unwrap();let first=pt_state(&b);
    let saved=b.clone();b.residual();let second=pt_state(&b);
    let mut restored=saved;restored.residual();assert_eq!(format!("{:?}",b),format!("{:?}",restored));
    b.residual();ja([first,second,pt_state(&b)])
}
#[cfg(not(test))]fn main(){
    use std::io::{self,BufRead};
    for line in io::stdin().lock().lines(){let line=line.unwrap();let v=line.split(',').collect::<Vec<_>>();assert_eq!(v.len(),10);
        let n=|i:usize|v[i].parse::<u32>().unwrap();let counter=n(1);let duration=n(2);let will=n(3);let ties=n(4);let status=n(5);
        assert!([0,3,9,27,81,243,729].contains(&counter));assert!(if counter==0{duration==0}else{duration==1||duration==2});assert!(will<=1&&ties<=1&&(status==0||status==2));
        let seed=std::array::from_fn(|i|{let x=n(i+6);assert!(x<65536);x});
        println!("{}",jo([("id",js(v[0])),("stages",pt_run(counter,duration,status,ties==1,will==1,seed))]).encode());
    }
}
#[cfg(test)]mod protect_transition_tests {use super::*;
    #[test]fn healthy_success_restarts_every_counter_and_restored_residual(){for counter in [0,3,9,27,81,243,729]{let v=pt_run(counter,if counter==0{0}else{1},0,true,true,[0;4]);assert_eq!(v.arr()[0].get("counter").int(),if counter==0{3}else{(counter*3).min(729)} as i64);}}
    #[test]fn no_will_act_preserves_counter_without_protect_draw(){for counter in [81,243,729]{let v=pt_run(counter,2,0,true,false,[0;4]);assert_eq!(v.arr()[0].get("counter").int(),counter as i64);assert!(v.arr()[0].get("words").arr().is_empty());}}
    #[test]fn success_expires_after_two_residuals(){let v=pt_run(729,1,0,true,true,[0;4]);assert_eq!(v.arr()[2].get("counter").int(),0);assert_eq!(v.arr()[2].get("duration").int(),0);}
}
