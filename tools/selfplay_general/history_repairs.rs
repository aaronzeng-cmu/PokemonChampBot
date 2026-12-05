// The legal prospective case p3l-fresh-111 reaches an Intimidate target at -6.
// These unit fixtures verify event semantics; whole games provide legality proof.
#[cfg(test)]mod history_repair_tests{
    use super::*;
    fn core()->Dispatch{unsafe{
        let p=pb_new(1);assert_eq!(pb_reset(p,0,DISPATCH_SETS.as_ptr(),[0,1,2,3,0,1,2,3].as_ptr(),77),0);
        let c=(&*p).envs[0].as_ref().unwrap().core.clone();pb_free(p);c
    }}
    #[test]fn intimidate_cap_keeps_zero_without_numeric_effect_or_competitive(){
        let mut c=core();c.journal.clear();c.state.roster.mons[6].stages[0]= -6;c.state.roster.mons[6].ability=A_COMPETITIVE;
        let state=c.state;let events=c.history.clone();let callbacks=c.callbacks.clone();let trace=c.chance_trace.clone();
        let mut changes=[0;7];changes[0]= -1;
        assert!(!c.boost(0,6,changes,A_INTIMIDATE,BoostMessage::Ability));
        assert_eq!(c.state,state);assert_eq!(c.history,events);assert_eq!(c.callbacks,callbacks);assert_eq!(c.chance_trace,trace);
        assert_eq!(c.journal.len(),1);assert_eq!(c.journal[0].kind,"-unboost");assert_eq!(c.journal[0].fields[1],jt("atk"));assert_eq!(c.journal[0].fields[2],jt("0"));
    }
    #[test]fn intimidate_mixed_caps_preserve_target_order_and_actual_drop(){
        let mut c=core();c.journal.clear();c.state.roster.mons[6].stages[0]= -5;c.state.roster.mons[7].stages[0]= -6;
        let mut changes=[0;7];changes[0]= -1;
        assert!(c.boost(0,6,changes,A_INTIMIDATE,BoostMessage::Ability));assert!(!c.boost(0,7,changes,A_INTIMIDATE,BoostMessage::Ability));
        assert_eq!(c.journal.len(),2);assert_eq!(c.journal[0].fields,vec![c.jp(6),jt("atk"),jt("1")]);assert_eq!(c.journal[1].fields,vec![c.jp(7),jt("atk"),jt("0")]);
        assert_eq!(c.mon(6).stages[0],-6);assert_eq!(c.mon(7).stages[0],-6);
    }
}
