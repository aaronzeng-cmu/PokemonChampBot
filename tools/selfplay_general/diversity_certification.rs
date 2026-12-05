// Read-only certification diagnostics. These exports cannot admit a team.
impl PreviewEnv {
    fn check_diversity_effects(&self)->Result<(),u32>{
        let b=self.battle.as_ref().ok_or(4u32)?;let c=&b.core;
        for side in 0..2{for (id,v) in &c.callbacks.sides[side]{
            if id!="tailwind"{return Err(3);}
            let keys:Vec<_>=v.object_ref_keys();
            if keys!=["duration","effectOrder","id","source","sourceSlot","target"]{return Err(3);}
            let source=v.get("source").int();let duration=v.get("duration").int();let order=v.get("effectOrder").int();
            if v.get("id").text()!=id||v.get("target")!=&ji(side as u32)||v.get("source")!=&ji(source)||v.get("duration")!=&ji(duration)||v.get("effectOrder")!=&ji(order)||source<0||source>=12||source as usize/6!=side||
                !c.state.roster.brought.contains(&(source as i32))||!(1..=4).contains(&duration)||order<0||order>=c.callbacks.next_order as i64||
                ![format!("p{}a",side+1),format!("p{}b",side+1)].contains(&v.get("sourceSlot").text().to_string()) {return Err(3);}
        }}Ok(())
    }
    fn certification_state(&self)->Result<J,u32>{
        self.check_diversity_effects()?;
        Ok(jo([("schema",js("native-diversity-certification-state-v1")),
            ("retention",self.retention()?),("callbacks",self.callback_json()?),
            ("constructor",self.constructor_state()?),("effects",self.diversity_state()?)]))
    }
    fn certification_protocol(&self)->Result<J,u32>{
        if self.battle.is_some(){self.check_diversity_effects()?;}
        Ok(jo([("schema",js("native-diversity-certification-protocol-v1")),
            ("dependencies",self.dependencies_state()?),("logging",self.logging_state()?),
            ("startup",self.startup_chance()?)]))
    }
}
impl J {
    fn object_ref_keys(&self)->Vec<&str>{match self{Self::Object(o)=>o.keys().map(String::as_str).collect(),_=>vec![]}}
}
#[cfg(test)]mod diversity_certification_tests {use super::*;
    fn env()->PreviewEnv{unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);
        let mut e=(&*p).envs[0].clone().unwrap();ppv_free(p);e.select([0,1,2,3,0,1,2,3],0).unwrap();let u=e.battle.as_ref().unwrap().core.state.roster.active[0] as usize;e.battle.as_mut().unwrap().core.tailwind(u);e.journal_sync();e.knowledge_sync();e}}
    #[test]fn new_side_effect_guards_are_readonly_and_snapshot_owned(){let e=env();let old=e.clone();assert!(e.certification_state().is_ok());assert!(e.certification_protocol().is_ok());assert_eq!(e,old);}
    #[test]fn side_field_drift_rejects_instead_of_disappearing(){for field in ["duration","effectOrder","id","source","sourceSlot","target","foreign"]{
        let mut e=env();e.battle.as_mut().unwrap().core.callbacks.sides[0].get_mut("tailwind").unwrap().put(field,ji(-1));assert_eq!(e.certification_state(),Err(3));}}
    #[test]fn unrecognized_side_effect_rejects(){let mut e=env();let c=&mut e.battle.as_mut().unwrap().core;c.callbacks.sides[0].insert("reflect".into(),cb_empty());assert_eq!(e.certification_state(),Err(3));}
}
