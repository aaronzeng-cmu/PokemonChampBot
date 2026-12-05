// Opt-in diagnostic output only; no actor export or mechanic reads the events.
impl Dispatch {
    fn fa_mon(&self,u:usize)->J {let p=self.mon(u);jo([
        ("uid",ji(u as u32)),("hp",ji(p.hp)),("status",js(status_name(p.status))),
        ("actions",ji(self.state.active_move_actions[u])),("pp",ja(p.pp.map(ji))),
        ("flinch",J::Bool(self.state.flinch[u]!=0)),
        ("volatile",J::Bool(self.callbacks.mons[u].volatiles.contains_key("flinch")))])}
    fn fa_event(&mut self,kind:&str,s:usize,t:usize,m:u32,before:Option<J>){
        if self.flinch_audit.is_none(){return;}
        let event=jo([("kind",js(kind)),("turn",ji(self.state.roster.turn)),
            ("position",ji(self.gen5.words.len() as u32)),("cursor",ja(self.gen5.seed.map(ji))),
            ("move",js(if m==0{""}else{bd_id(4,m)})),("source",ji(s as u32)),
            ("before",before.unwrap_or(J::Null)),("after",self.fa_mon(t))]);
        self.flinch_audit.as_mut().unwrap().push(event);
    }
}
#[no_mangle]pub unsafe extern "C" fn pfa_enable(p:*mut PreviewPool,index:usize)->u32 {
    if p.is_null()||index>=(&*p).envs.len(){return 1;}
    let e=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
    if !e.continuous||!e.journal_valid||e.state.revision!=1{return 2;}
    let c=&mut e.battle.as_mut().unwrap().core;if c.flinch_audit.is_some(){return 2;}
    c.flinch_audit=Some(vec![]);0
}
#[no_mangle]pub unsafe extern "C" fn pfa_json(p:*const PreviewPool,index:usize,out:*mut u8,capacity:usize,written:*mut usize)->u32 {
    if p.is_null()||written.is_null()||index>=(&*p).envs.len(){return 1;}
    let e=match &(&*p).envs[index]{Some(e)=>e,None=>return 4};
    if !e.continuous||!e.journal_valid{return 3;}
    let c=match &e.battle{Some(b)=>&b.core,None=>return 4};
    let events=match &c.flinch_audit{Some(xs)=>xs,None=>return 3};let text=ja(events.clone()).encode();
    ptr::write(written,text.len());if out.is_null(){return if capacity==0{0}else{1};}if capacity<text.len(){return 2;}
    ptr::copy_nonoverlapping(text.as_ptr(),out,text.len());0
}
#[cfg(test)]mod flinch_audit_tests {use super::*;
    fn env()->Dispatch{unsafe{let p=pb_new(1);assert_eq!(pb_reset(p,0,DISPATCH_SETS.as_ptr(),[0,1,2,3,0,1,2,3].as_ptr(),42),0);let c=(&*p).envs[0].as_ref().unwrap().core.clone();pb_free(p);c}}
    #[test]fn disabled_record_is_readonly(){let mut c=env();let old=c.clone();c.fa_event("block",0,0,M_PROTECT,None);assert_eq!(c,old);}
    #[test]fn enabled_trace_does_not_consume_rng_or_change_mechanics(){let mut c=env();c.flinch_audit=Some(vec![]);let old=c.clone();c.fa_event("block",0,0,M_PROTECT,None);assert_eq!(c.flinch_audit.as_ref().unwrap().len(),1);c.flinch_audit=old.flinch_audit.clone();assert_eq!(c,old);}
    #[test]fn clone_owns_trace_and_transient_flag(){let mut c=env();c.flinch_audit=Some(vec![]);c.state.flinch[0]=1;let old=c.clone();c.fa_event("block",0,0,M_PROTECT,None);assert!(old.flinch_audit.as_ref().unwrap().is_empty());assert_eq!(old.state.flinch[0],1);}
    #[test]fn trace_is_not_in_actor_or_core_abi(){let mut c=env();let old=c.state;c.flinch_audit=Some(vec![]);c.fa_event("expire",0,0,0,None);assert_eq!(c.state,old);}
    #[test]fn struggle_block_keeps_canonical_move_and_expiry_has_no_move(){let mut c=env();c.flinch_audit=Some(vec![]);let old=c.gen5.clone();c.fa_event("block",0,0,M_STRUGGLE,None);c.fa_event("expire",0,0,0,None);let xs=c.flinch_audit.as_ref().unwrap();assert_eq!(xs[0].get("move"),&js("struggle"));assert_eq!(xs[1].get("move"),&js(""));assert_eq!(c.gen5,old);}
}
