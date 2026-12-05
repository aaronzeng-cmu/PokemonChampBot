// Trusted constructor and dynamic primitive comparisons; no retained fields added.
fn constructor_type_name(n:u32)->String {let id=bd_id(5,n);let mut chars=id.chars();match chars.next(){Some(c)=>format!("{}{}",c.to_uppercase(),chars.as_str()),None=>String::new()}}
impl PreviewEnv {
    fn constructor_state(&self)->Result<J,u32>{
        if self.battle.is_some()&&!self.journal_valid{return Err(3);}
        let mons=ja((0..12).map(|u|{
            if self.battle.as_ref().map(|b|!b.core.state.roster.brought.contains(&(u as i32))).unwrap_or(false){return J::Null;}
            let s=self.state.sets[u];let p=self.battle.as_ref().map(|b|b.core.mon(u)).unwrap_or_else(||initialize(&s));
            let speed=self.battle.as_ref().map(|b|b.core.cached_speed[u]).unwrap_or(p.stats[5] as i32);
            let types:Vec<_>=p.types.into_iter().filter(|&t|t!=0).collect();
            jo([("species",ji(p.species)),("base_species",ji(p.base_species)),("stats",stat_j(p.stats,false)),
                ("boosts",ja(p.stages.map(ji))),("ability",ji(p.ability)),("base_ability",ji(p.base_ability)),("item",ji(p.item)),
                ("status",js(status_name(p.status))),("types",ja(types.iter().map(|&t|ji(t)))),
                ("apparent_type",js(&types.iter().map(|&t|constructor_type_name(t)).collect::<Vec<_>>().join("/"))),
                ("weight_hg",ji(DISPATCH_WEIGHT[p.species as usize])),("speed",ji(speed)),("max_hp",ji(p.max_hp)),("hp",ji(p.hp))])
        }));
        let sides=ja((0..2).map(|s|{
            let (pokemon,active)=match &self.battle {
                None=>((s*6..s*6+6).map(|u|ji(u as u32)).collect::<Vec<_>>(),vec![ji(-1),ji(-1)]),
                Some(b)=>(b.core.state.roster.brought[s*6..s*6+4].iter().map(|&u|ji(u)).collect(),b.core.state.roster.active[s*2..s*2+2].iter().map(|&u|ji(u)).collect())};
            jo([("pokemon",ja(pokemon)),("active",ja(active))])
        }));
        Ok(jo([("schema",js("native-constructor-v1")),("mons",mons),("sides",sides)]))
    }
}
#[cfg(test)]mod constructor_tests{use super::*;
    fn env(selected:bool)->PreviewEnv{unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);
        if selected{ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);}let e=(&*p).envs[0].as_ref().unwrap().clone();ppv_free(p);e}}
    #[test]fn preview_and_entry_exports_are_readonly(){for selected in [false,true]{let e=env(selected);let old=e.clone();let j=e.constructor_state().unwrap();assert_eq!(e,old);
        assert_eq!(j.get("sides").arr()[0].get("pokemon").arr().len(),if selected{4}else{6});}}
    #[test]fn dynamic_hp_weight_speed_and_stats_are_independent(){let mut e=env(true);let before=e.constructor_state().unwrap();
        let b=e.battle.as_mut().unwrap();b.core.state.roster.mons[0].hp-=1;b.core.cached_speed[0]+=1;
        assert_ne!(e.constructor_state().unwrap(),before);let j=e.constructor_state().unwrap();
        assert_eq!(j.get("mons").arr()[0].get("weight_hg"),&ji(DISPATCH_WEIGHT[e.state.sets[0].species as usize]));}
    #[test]fn pruned_roster_values_do_not_enter_export_and_patch_rejects(){let mut e=env(true);let old=e.constructor_state().unwrap();
        e.battle.as_mut().unwrap().core.state.roster.mons[4].hp=1;assert_eq!(e.constructor_state().unwrap(),old);
        e.journal_valid=false;assert_eq!(e.constructor_state(),Err(3));}
}
