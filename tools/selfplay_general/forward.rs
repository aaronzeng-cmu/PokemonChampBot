// Read-only canonical forward owners and complete constructor action tables.
include!("forward_dex.rs");
impl PreviewEnv {
    fn forward_state(&self)->Result<J,u32>{
        if self.battle.is_some()&&!self.journal_valid{return Err(3);}
        Ok(jo([("schema",js("native-forward-v1")),("field",jo([("id",js("")),("battle",ji(0))])),
            ("sides",ja((0..2).map(|s|jo([("n",ji(s)),("battle",ji(0)),("foe",ji(1-s)),("ally",J::Null)])))),
            ("actions",jo([("battle",ji(0)),("dex",js("current")),("tables",fw_tables())])),
            ("dispatch_phase",js(if self.battle.is_some(){"retained"}else{"preview"}))]))
    }
}
#[cfg(test)]mod forward_tests{use super::*;
    #[test]fn forward_export_is_readonly_and_entry_stage_is_explicit(){unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);
        let e=(&*p).envs[0].as_ref().unwrap();let old=e.clone();let v=e.forward_state().unwrap();assert_eq!(e,&old);assert_eq!(v.get("dispatch_phase"),&js("preview"));
        ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);let e=(&*p).envs[0].as_ref().unwrap();assert_eq!(e.forward_state().unwrap().get("dispatch_phase"),&js("retained"));ppv_free(p);}}
    #[test]fn invalid_history_rejects_without_changing_forward_owners(){unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);
        let e=(&mut *p).envs[0].as_mut().unwrap();e.journal_valid=false;let old=e.clone();assert_eq!(e.forward_state(),Err(3));assert_eq!(e,&old);ppv_free(p);}}
}
