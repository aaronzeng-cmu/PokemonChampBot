// Read-only independent lifecycle control values. Never actor or policy input.
impl PreviewEnv {
    fn control(&self)->Result<J,u32>{
        if !self.journal_valid{return Err(3);}let b=self.battle.as_ref().ok_or(4u32)?;
        let c=&b.core;let r=&c.state.roster;
        if !c.faint_queue.is_empty(){return Err(3);}
        let mons=ja((0..12).map(|u|{
            if !r.brought.contains(&(u as i32)){return J::Null;}let p=c.mon(u);
            let slot=r.active.iter().position(|&x|x==u as i32);
            // Fainted reserves cannot re-enter this cohort (no revival). Their
            // stale switch flags are omitted explicitly, not equated to false.
            let dead_bench=slot.is_none()&&c.public_fainted[u];
            let flag=slot.map(|s|if b.force[s]==0{0}else if p.hp>0{2}else{1}).unwrap_or(0);
            jo([("switch_flag",if dead_bench{J::Null}else{ji(flag)}),
                ("skip_before_switch_out",if dead_bench{J::Null}else{J::Bool(slot.map(|s|b.force[s]!=0&&p.hp>0).unwrap_or(false))}),
                ("faint_queued",J::Bool(c.public_fainted[u])),("fainted",J::Bool(c.public_fainted[u])),
                ("active",J::Bool(slot.is_some()&&p.hp>0)),("started",J::Bool(c.callbacks.mons[u].started)),
                ("active_turns",ji(p.active_turns)),("active_move_actions",ji(c.state.active_move_actions[u])),("last_move",ji(p.last_move))])
        }));
        let sides=ja((0..2).map(|s|jo([("requires_action",J::Bool(r.phase==1||((r.phase==2||r.phase==3)&&b.force[s*2..s*2+2].iter().any(|&x|x!=0))))])));
        Ok(jo([("schema",js("native-control-v1")),("mons",mons),("sides",sides),
            ("request_state",js(if r.phase==1{"move"}else if r.phase==4{""}else{"switch"})),
            ("turn",ji(r.turn)),("started",J::Bool(true)),("ended",J::Bool(r.phase==4)),
            ("mid_turn",J::Bool(r.phase!=1)),("winner",ji(b.winner))]))
    }
}
#[cfg(test)]mod control_tests{use super::*;
    fn env()->PreviewEnv{unsafe{let p=ppv_new(1);assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0),0);
        assert_eq!(ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0),0);let e=(&*p).envs[0].as_ref().unwrap().clone();ppv_free(p);e}}
    #[test]fn export_is_read_only_and_rejects_patched_history(){let mut e=env();let old=e.clone();assert!(e.control().is_ok());assert_eq!(e,old);
        e.journal_valid=false;assert_eq!(e.control(),Err(3));}
    #[test]fn pending_faint_rejects_and_clone_owns_control_values(){let mut e=env();let old=e.clone();let b=e.battle.as_mut().unwrap();b.force[0]=1;b.core.state.active_move_actions[0]+=1;
        assert_ne!(e.control(),old.control());assert_eq!(old,env());
        let b=e.battle.as_mut().unwrap();b.core.faint_queue.push(0);assert_eq!(e.control(),Err(3));}
    #[test]fn reserve_faint_flags_are_explicitly_absent(){let mut e=env();let b=e.battle.as_mut().unwrap();b.core.public_fainted[2]=true;b.core.state.roster.mons[2].hp=0;
        let mut v=e.control().unwrap();if let J::Array(mons)=v.object().get_mut("mons").unwrap(){assert_eq!(mons[2].object()["switch_flag"],J::Null);assert_eq!(mons[2].object()["skip_before_switch_out"],J::Null);}else{panic!("mons expected");}}
}
