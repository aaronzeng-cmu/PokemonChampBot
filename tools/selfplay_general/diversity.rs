// Diagnostic extension. Old two-team omission and admission proofs do not
// certify the additional side condition, Dex dependencies or chance paths.
impl Dispatch {
    fn tailwind(&mut self,u:usize)->bool {
        let side=u/6;
        if self.callbacks.sides[side].contains_key("tailwind"){return false;}
        let order=self.callbacks.next_order;self.callbacks.next_order+=1;
        self.callbacks.sides[side].insert("tailwind".into(),jo([
            ("id",js("tailwind")),("target",ji(side as u32)),("source",ji(u as u32)),
            ("sourceSlot",js(&self.callback_slot(u))),("duration",ji(4)),("effectOrder",ji(order))]));
        self.je("-sidestart",vec![JournalArg::Side(side),jt("move: Tailwind")]);true
    }
    fn tailwind_residual(&mut self,side:usize){
        let v=self.callbacks.sides[side].get_mut("tailwind").unwrap();
        let duration=v.get("duration").int()-1;v.put("duration",ji(duration));
        if duration==0 {self.callbacks.sides[side].remove("tailwind");
            self.je("-sideend",vec![JournalArg::Side(side),jt("move: Tailwind")]);}
    }
}
impl PreviewEnv {
    fn diversity_state(&self)->Result<J,u32>{
        let b=self.battle.as_ref().ok_or(4u32)?;let c=&b.core;
        Ok(jo([("schema",js("native-diversity-effects-v1")),
            ("sides",ja(c.callbacks.sides.iter().cloned().map(J::Object))),
            ("active_speeds",ja((0..12).map(|u|if c.state.roster.active.contains(&(u as i32)){ji(c.speed(u))}else{J::Null})))]))
    }
}
#[cfg(test)]mod diversity_tests {use super::*;
    fn core()->Dispatch{unsafe{let p=ppv_new(1);assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0),0);
        let mut e=(&*p).envs[0].clone().unwrap();ppv_free(p);e.select([0,1,2,3,0,1,2,3],0).unwrap();e.battle.unwrap().core}}
    #[test]fn tailwind_is_owned_side_state_with_exact_lifetime(){let mut c=core();let u=c.state.roster.active[0] as usize;
        let speed=c.speed(u);let order=c.callbacks.next_order;assert!(c.tailwind(u));assert_eq!(c.speed(u),speed*2);
        assert_eq!(c.callbacks.next_order,order+1);let saved=c.clone();assert!(!c.tailwind(u));assert_eq!(c,saved);
        for duration in (1..=3).rev(){c.tailwind_residual(0);assert_eq!(c.callbacks.sides[0]["tailwind"].get("duration"),&ji(duration));}
        c.tailwind_residual(0);assert_eq!(c.speed(u),speed);assert!(c.callbacks.sides[0].is_empty());assert!(!saved.callbacks.sides[0].is_empty());}
    #[test]fn tailwind_paralysis_combines_before_rounding(){let mut c=core();let u=c.state.roster.active[0] as usize;
        c.state.roster.mons[u].stats[5]=101;c.state.roster.mons[u].stages[4]=0;c.state.roster.mons[u].status=2;
        assert_eq!(c.speed(u),50);assert!(c.tailwind(u));assert_eq!(c.speed(u),101);}
    #[test]fn fainted_target_does_not_receive_tailwind_or_paralysis_modifiers(){let mut c=core();let u=c.state.roster.active[0] as usize;
        c.state.roster.mons[u].stats[5]=101;c.state.roster.mons[u].stages[4]=0;c.state.roster.mons[u].status=2;c.tailwind(u);
        c.state.roster.mons[u].hp=0;assert_eq!(c.speed(u),101);}
    #[test]fn public_tailwind_never_constructs_a_phantom_creature(){unsafe{
        let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);
        let mut e=(&*p).envs[0].clone().unwrap();ppv_free(p);e.select([0,1,2,3,0,1,2,3],0).unwrap();
        let count=e.knowledge[0].as_ref().unwrap().get("creatures").clone();
        let c=&mut e.battle.as_mut().unwrap().core;let u=c.state.roster.active[0] as usize;assert!(c.tailwind(u));
        e.journal_sync();e.knowledge_sync();let k=e.knowledge[0].as_ref().unwrap();
        assert_eq!(k.get("creatures"),&count);assert_eq!(k.get("side_conditions").get("ally").get("tailwind").get("remaining_range"),&ja([ji(4),ji(4)]));
        for _ in 0..4{e.battle.as_mut().unwrap().core.tailwind_residual(0);}e.journal_sync();e.knowledge_sync();
        assert_eq!(e.knowledge[0].as_ref().unwrap().get("creatures"),&count);
        assert_eq!(e.knowledge[0].as_ref().unwrap().get("side_conditions").get("ally").get("tailwind"),&J::Null);
    }}
}
