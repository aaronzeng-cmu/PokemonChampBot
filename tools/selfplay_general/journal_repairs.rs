// Public callback repairs over the sealed P3f kernel. No admission.
#[derive(Clone,Copy,PartialEq)]
enum BoostMessage {Primary,Secondary,SelfMove,Ability,SelfAbility}
impl Dispatch {
    fn boost(&mut self,s:usize,t:usize,changes:[i32;7],detail:u32,cause:BoostMessage)->bool {
        if self.mon(t).hp==0{return false;}let mut success=false;
        let initial=self.mon(t).stages;
        let capped:[i32;7]=std::array::from_fn(|n|(initial[n]+changes[n]).clamp(-6,6)-initial[n]);
        for n in 0..7 {
            // The pinned sparse boost proposal contains only requested stats.
            if changes[n]==0{continue;}
            let old=self.mon(t).stages[n];let v=(old+capped[n]).clamp(-6,6);let delta=v-old;
            self.state.roster.mons[t].stages[n]=v;
            if delta!=0{success=true;self.event(6,s,t,delta,(n as u32)<<24|detail);}
            if delta!=0||matches!(cause,BoostMessage::Primary|BoostMessage::SelfAbility){
                // getCappedBoost may erase the original sign. At the lower
                // cap Battle.boost selects -unboost even for zero change.
                let kind=if capped[n]<0||v== -6{"-unboost"}else{"-boost"};
                self.je(kind,vec![self.jp(t),jt(["atk","def","spa","spd","spe","accuracy","evasion"][n]),jt(&delta.abs().to_string())]);
            }
            if delta<0&&s/6!=t/6&&self.mon(t).ability==A_COMPETITIVE {
                let mut c=[0;7];c[2]=2;
                if self.mon(t).stages[2]<6{self.je("-ability",vec![self.jp(t),jt("Competitive"),jt("boost")]);}
                self.boost(t,t,c,A_COMPETITIVE,BoostMessage::SelfAbility);
            }
        }success
    }
}
#[cfg(test)]mod journal_repair_tests{
    use super::*;
    fn core()->Dispatch{unsafe{
        let p=pb_new(1);let bring=[0,1,2,3,0,1,2,3];assert_eq!(pb_reset(p,0,DISPATCH_SETS.as_ptr(),bring.as_ptr(),77),0);
        let c=(&*p).envs[0].as_ref().unwrap().core.clone();pb_free(p);c
    }}
    #[test]fn primary_caps_keep_sparse_zero_events(){
        let mut c=core();c.journal.clear();c.state.roster.mons[0].stages[2]=6;
        let mut change=[0;7];change[2]=2;assert!(!c.boost(0,0,change,0,BoostMessage::Primary));
        assert_eq!(c.journal.len(),1);assert_eq!(c.journal[0].kind,"-boost");assert_eq!(c.journal[0].fields[2],jt("0"));
    }
    #[test]fn secondary_and_self_caps_are_silent(){
        for cause in [BoostMessage::Secondary,BoostMessage::SelfMove,BoostMessage::Ability]{
            let mut c=core();c.journal.clear();c.state.roster.mons[0].stages[2]=6;
            let mut change=[0;7];change[2]=2;c.boost(0,0,change,0,cause);assert!(c.journal.is_empty());
        }
    }
    #[test]fn competitive_self_ability_cap_has_zero_without_ability_message(){
        let mut c=core();c.journal.clear();c.state.roster.mons[0].stages[2]=6;
        let mut change=[0;7];change[2]=2;c.boost(0,0,change,0,BoostMessage::SelfAbility);
        assert_eq!(c.journal.len(),1);assert_eq!(c.journal[0].fields[2],jt("0"));
    }
    #[test]fn lower_cap_uses_unboost_zero(){
        let mut c=core();c.journal.clear();c.state.roster.mons[0].stages[0]= -6;
        let mut change=[0;7];change[0]= -1;c.boost(6,0,change,0,BoostMessage::Primary);
        assert_eq!(c.journal[0].kind,"-unboost");assert_eq!(c.journal[0].fields[2],jt("0"));
    }
    #[test]fn cure_rejects_knockout_without_mutation_or_evidence(){
        let mut c=core();c.journal.clear();c.state.roster.mons[0].hp=0;c.state.roster.mons[0].status=6;c.state.roster.mons[0].status_turns=2;
        let before=c.clone();c.cure(0,0,"[msg]");assert_eq!(c,before);
    }
    #[test]fn calm_mind_partial_and_full_caps_keep_each_primary_stat(){
        for spd in [4,6]{let mut c=core();c.journal.clear();c.state.roster.mons[0].stages[2]=6;c.state.roster.mons[0].stages[3]=spd;
            let mut change=[0;7];change[2]=1;change[3]=1;c.boost(0,0,change,0,BoostMessage::Primary);
            assert_eq!(c.journal.len(),2);assert_eq!(c.journal[0].fields[2],jt("0"));assert_eq!(c.journal[1].fields[2],jt(if spd==6{"0"}else{"1"}));
        }
    }
    #[test]fn parting_shot_both_lower_caps_keep_zero_without_success(){
        let mut c=core();c.journal.clear();c.state.roster.mons[0].stages[0]= -6;c.state.roster.mons[0].stages[2]= -6;
        let mut change=[0;7];change[0]= -1;change[2]= -1;assert!(!c.boost(6,0,change,0,BoostMessage::Primary));
        assert_eq!(c.journal.len(),2);assert!(c.journal.iter().all(|e|e.kind=="-unboost"&&e.fields[2]==jt("0")));
    }
    #[test]fn self_defrost_keeps_move_source_before_move(){
        for (u,slot,name) in [(2,3,"Flare Blitz"),(5,0,"Scald")]{
            let mut c=core();c.journal.clear();c.state.roster.active[0]=u as i32;c.state.roster.mons[u].status=6;c.state.roster.mons[u].status_turns=3;
            c.move_action(0,TurnChoice{slot,target:1,flags:0},true).unwrap();
            assert_eq!(c.journal[0].kind,"-curestatus");assert_eq!(c.journal[0].fields[2],jt(&format!("[from] move: {}",name)));assert_eq!(c.journal[1].kind,"move");
        }
    }
    #[test]fn flinch_prevents_self_defrost_and_pp_use(){
        let mut c=core();c.journal.clear();c.state.roster.active[0]=2;c.state.roster.mons[2].status=6;c.state.roster.mons[2].status_turns=3;c.state.flinch[2]=1;
        let pp=c.mon(2).pp;c.move_action(0,TurnChoice{slot:3,target:1,flags:0},true).unwrap();
        assert_eq!(c.mon(2).status,6);assert_eq!(c.mon(2).pp,pp);assert_eq!(c.journal.len(),1);assert_eq!(c.journal[0].kind,"cant");
    }
    #[test]fn incoming_fire_and_scald_thaw_only_survivors(){
        for (u,slot) in [(2,3),(5,0)]{for lethal in [false,true]{
            let mut c=core();c.journal.clear();c.state.roster.active[0]=u;c.state.roster.active[2]=7;
            c.state.roster.mons[7].status=6;c.state.roster.mons[7].status_turns=3;if lethal{c.state.roster.mons[7].hp=1;}
            c.move_action(0,TurnChoice{slot,target:1,flags:0},true).unwrap();c.jfaints();
            let cures:Vec<_>=c.journal.iter().filter(|e|e.kind=="-curestatus").collect();
            if lethal{assert_eq!(c.mon(7).hp,0);assert!(cures.is_empty());assert!(c.journal.iter().any(|e|e.kind=="faint"));}
            else{assert!(c.mon(7).hp>0);assert_eq!(cures.len(),1);assert_eq!(cures[0].fields[2],jt("[msg]"));}
        }}
    }
    #[test]fn spread_empty_mixed_single_hit_and_no_targets_are_distinct(){
        // Accuracy/evasion stages here are trusted unit fixtures, never actor
        // admission evidence. Whole legal games are compared independently.
        for (protects,misses,hits) in [(2,0,0),(1,1,0),(0,2,0),(1,0,1)]{
            let mut found=false;
            for seed in 1..256{
                let mut c=core();c.journal.clear();c.state.seed=seed;c.state.roster.active[0]=4;
                c.state.roster.mons[6].protect=(protects>0) as u32;c.state.roster.mons[7].protect=(protects==2) as u32;
                if misses>0{c.state.roster.mons[4].stages[5]= -6;}
                c.move_action(0,TurnChoice{slot:0,target:1,flags:0},true).unwrap();
                if c.journal.iter().filter(|e|e.kind=="-miss").count()!=misses{continue;}
                let ev=c.journal.iter().find(|e|e.kind=="move").unwrap();
                assert_eq!(ev.fields.last(),Some(&jt(if hits==0{"[spread] "}else{"[spread] p2b"})));found=true;break;
            }assert!(found);
        }
        let mut c=core();c.journal.clear();c.state.roster.active[0]=4;c.state.roster.mons[6].hp=0;c.state.roster.mons[7].hp=0;
        c.move_action(0,TurnChoice{slot:0,target:1,flags:0},true).unwrap();
        assert_eq!(c.journal[0].fields.last(),Some(&jt("[notarget]")));
    }
    #[test]fn later_protect_is_reported_before_earlier_target_accuracy_miss(){
        let mut found=false;for seed in 1..256{
            let mut c=core();c.journal.clear();c.state.seed=seed;c.state.roster.active[0]=4;
            c.state.roster.mons[7].protect=1;c.state.roster.mons[4].stages[5]= -6;
            c.move_action(0,TurnChoice{slot:0,target:1,flags:0},true).unwrap();
            if let Some(miss)=c.journal.iter().position(|e|e.kind=="-miss"){
                let protect=c.journal.iter().position(|e|e.kind=="-activate").unwrap();assert!(protect<miss);found=true;break;
            }
        }assert!(found);
    }
}
