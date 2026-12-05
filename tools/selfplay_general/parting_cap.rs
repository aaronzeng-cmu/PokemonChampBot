// Parting Shot onHit has no false return at stat caps; only selfSwitch is deleted.
// Successful hit still reaches both original Update events. No actor/admission API.
#[cfg(test)]mod parting_cap_tests{
    use super::*;
    fn core()->Dispatch{unsafe{
        let p=pb_new(1);assert_eq!(pb_reset(p,0,DISPATCH_SETS.as_ptr(),[0,1,2,3,0,1,2,3].as_ptr(),77),0);
        let mut c=(&*p).envs[0].as_ref().unwrap().core.clone();pb_free(p);
        for u in [0,1,6,7]{let m=&mut c.state.roster.mons[u];m.hp=100;m.max_hp=100;m.ability=0;m.item=0;m.status=0;m.protect=0;}
        c.state.roster.mons[0].moves[0]=M_PARTING_SHOT;c.state.roster.mons[0].pp[0]=20;
        c.cached_speed=[100;12];c.inert_draws=0;c.journal.clear();c.history.clear();
        c.gen5=Gen5Stream{enabled:true,seed:[77,12,13,14],words:vec![]};c
    }}
    #[test]fn both_capped_hit_keeps_updates_without_drop_or_pivot(){
        let mut c=core();c.state.roster.mons[6].stages[0]= -6;c.state.roster.mons[6].stages[2]= -6;
        c.move_action(0,TurnChoice{slot:0,target:1,flags:0},true).unwrap();
        assert_eq!(c.inert_draws,6);assert_eq!(c.gen5.words.len(),7);
        assert!(!c.history.iter().any(|e|e.kind==6||e.kind==18));
        let zeros:Vec<_>=c.journal.iter().filter(|e|e.kind=="-unboost").collect();assert_eq!(zeros.len(),2);
        assert_eq!(zeros[0].fields[2],jt("0"));assert_eq!(zeros[1].fields[2],jt("0"));
    }
    #[test]fn one_capped_stat_still_drops_other_stat_and_allows_pivot(){
        let mut c=core();c.state.roster.mons[6].stages[0]= -6;c.state.roster.mons[6].stages[2]= -5;
        c.move_action(0,TurnChoice{slot:0,target:1,flags:0},true).unwrap();
        assert_eq!(c.inert_draws,6);assert_eq!(c.mon(6).stages[2],-6);
        assert_eq!(c.history.iter().filter(|e|e.kind==6).count(),1);assert_eq!(c.history.iter().filter(|e|e.kind==18).count(),1);
    }
    #[test]fn protected_hit_does_not_gain_post_hit_updates(){
        let mut c=core();c.state.roster.mons[6].protect=1;
        c.move_action(0,TurnChoice{slot:0,target:1,flags:0},true).unwrap();
        assert_eq!(c.inert_draws,0);assert!(!c.history.iter().any(|e|e.kind==6||e.kind==18));
    }
}
