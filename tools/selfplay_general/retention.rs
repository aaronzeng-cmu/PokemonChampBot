// Read-only trusted retention checks. No actor or transition consumes this export.
impl PreviewEnv {
    fn retention(&self)->Result<J,u32>{
        let b=self.battle.as_ref().ok_or(4u32)?;
        if !self.journal_valid{return Err(3);}let c=&b.core;let r=&c.state.roster;
        // Native consistency is separate from independent simulator equivalence.
        if c.state.finished_turns+1!=r.turn||c.state.action_count>4||
            r.order!=std::array::from_fn(|i|(i%6) as u32)||
            self.journal_cursor!=c.journal.len()||
            (0..2).any(|s|self.knowledge[s].is_none()||self.knowledge_cursor[s]!=self.public_events[s].len())||
            c.state.action_order[..c.state.action_count as usize].iter().any(|&s|!(0..4).contains(&s))||
            c.state.action_order[c.state.action_count as usize..].iter().any(|&s|s!=-1)||
            r.mons.iter().any(|p|p.sleep_turns!=0||p.toxic_turns!=0||p.attacked_this_turn!=0||p.ability_started>1||p.item_started>1){return Err(3);}
        let mons=ja((0..12).map(|u|{
            if !r.brought.contains(&(u as i32)){return J::Null;}let p=c.mon(u);
            let position=r.brought[u/6*6..u/6*6+4].iter().position(|&n|n==u as i32).unwrap();
            let mega=if r.mega_used[u/6]==0{mega_form(p.species,p.item).map(|x|x.0).unwrap_or(0)}else{0};
            jo([("position",ji(position as u32)),("base_types",ja(TYPES[self.state.sets[u].species as usize].map(ji))),
                ("base_stats",ja(p.stats.map(ji))),("base_max_hp",ji(p.max_hp)),
                ("base_pp",ja(p.pp.map(ji))),("base_max_pp",ja(p.max_pp.map(ji))),
                ("mega_capability",ji(mega)),("ate_berry",J::Bool(p.original_item==I_SITRUS_BERRY&&p.item==0))])
        }));
        let sides=ja((0..2).map(|s|{let fainted=r.brought[s*6..s*6+4].iter().filter(|&&u|c.public_fainted[u as usize]).count();
            jo([("pokemon_left",ji((4-fainted) as u32)),("total_fainted",ji(fainted as u32))])}));
        Ok(jo([("schema",js("native-retention-v1")),("mons",mons),("sides",sides)]))
    }
}
#[cfg(test)]mod retention_tests{
    use super::*;
    fn env()->PreviewEnv{unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);
        ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);let e=(&*p).envs[0].as_ref().unwrap().clone();ppv_free(p);e}}
    #[test]fn retained_legacy_zero_fields_reject_corruption(){for field in 0..3{let mut e=env();let m=&mut e.battle.as_mut().unwrap().core.state.roster.mons[0];
        match field{0=>m.sleep_turns=1,1=>m.toxic_turns=1,_=>m.attacked_this_turn=1};assert_eq!(e.retention(),Err(3));}}
    #[test]fn journal_and_knowledge_cursors_reject_corruption(){let mut e=env();assert!(e.retention().is_ok());e.journal_cursor+=1;assert_eq!(e.retention(),Err(3));
        let mut e=env();e.knowledge_cursor[1]+=1;assert_eq!(e.retention(),Err(3));}
    #[test]fn action_prefix_and_legacy_roster_order_reject_corruption(){let mut e=env();e.battle.as_mut().unwrap().core.state.action_order[3]=0;assert_eq!(e.retention(),Err(3));
        let mut e=env();e.battle.as_mut().unwrap().core.state.roster.order.swap(0,1);assert_eq!(e.retention(),Err(3));}
    #[test]fn retention_is_read_only_and_patched_history_rejects(){let mut e=env();let old=e.clone();assert!(e.retention().is_ok());assert_eq!(e,old);
        e.journal_valid=false;assert_eq!(e.retention(),Err(3));}
}
