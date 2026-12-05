// Complete raw simulator requests and static identities. Trusted diagnostics only.
impl PreviewEnv {
    fn transport_details(&self,u:usize)->String {
        let s=self.state.sets[u];let species=self.battle.as_ref().filter(|b|b.core.state.roster.brought.contains(&(u as i32)))
            .map(|b|b.core.mon(u).species).unwrap_or(s.species);
        let g=gender_name(self.state.genders[u]);
        format!("{}{}{}",jr_name(0,species),if s.level==100{String::new()}else{format!(", L{}",s.level)},
            if g.is_empty(){String::new()}else{format!(", {}",g)})
    }
    fn transport(&self)->Result<J,u32>{
        if self.battle.is_some()&&!self.journal_valid{return Err(3);}
        let preview=self.battle.is_none();
        let members=|s:usize|->Vec<usize>{match &self.battle{Some(b)=>b.core.state.roster.brought[s*6..s*6+4].iter().map(|&u|u as usize).collect(),None=>(s*6..s*6+6).collect()}};
        let requests=ja((0..2).map(|side|{
            if self.battle.as_ref().map(|b|b.core.state.roster.phase==4).unwrap_or(false){return J::Null;}
            let pokemon=ja(members(side).into_iter().enumerate().map(|(position,u)|{
                let s=self.state.sets[u];let p=self.battle.as_ref().map(|b|b.core.mon(u)).unwrap_or_else(||initialize(&s));
                let condition=if p.hp==0{"0 fnt".into()}else{format!("{}/{}{}",p.hp,p.max_hp,if p.status==0{String::new()}else{format!(" {}",status_name(p.status))})};
                jo([("ident",js(&format!("p{}: r{}",side+1,u%6))),("details",js(&self.transport_details(u))),
                    ("condition",js(&condition)),("active",J::Bool(position<2)),("stats",stat_j(p.stats,false)),
                    ("moves",ja(s.moves.map(|m|js(bd_id(4,m))))),("baseAbility",js(bd_id(2,p.base_ability))),
                    ("item",js(bd_id(1,p.item))),("pokeball",js("pokeball")),("ability",js(bd_id(2,p.ability))),
                    ("commanding",J::Bool(false)),("reviving",J::Bool(false))])
            }));
            let mut request=jo([("side",jo([("name",js(if side==0{"p1"}else{"p2"})),("id",js(if side==0{"p1"}else{"p2"})),("pokemon",pokemon)]))]);
            if preview{request.put("teamPreview",J::Bool(true));request.put("maxChosenTeamSize",ji(4));return request;}
            let b=self.battle.as_ref().unwrap();let phase=b.core.state.roster.phase;
            let required=|s:usize|phase==1||b.force[s*2..s*2+2].iter().any(|&x|x!=0);
            if !required(side){request.put("wait",J::Bool(true));}
            else {
                if phase==1{request.put("active",ja((side*2..side*2+2).map(|slot|self.move_menu(b.core.state.roster.active[slot] as usize))));}
                else{request.put("forceSwitch",ja(b.force[side*2..side*2+2].iter().map(|&x|J::Bool(x!=0))));}
                if !required(1-side){request.put("noCancel",J::Bool(true));}
            }request
        }));
        let mons=ja((0..12).map(|u|{
            if !preview&&!members(u/6).contains(&u){return J::Null;}
            let s=self.state.sets[u];jo([("name",js(&format!("r{}",u%6))),("fullname",js(&format!("p{}: r{}",u/6+1,u%6))),
                ("details",js(&self.transport_details(u))),("level",ji(s.level)),("gender",js(gender_name(self.state.genders[u]))),("pokeball",js("pokeball"))])
        }));
        Ok(jo([("schema",js("native-transport-v1")),("requests",requests),("mons",mons),
            ("sides",ja((0..2).map(|s|jo([("id",js(if s==0{"p1"}else{"p2"})),("name",js(if s==0{"p1"}else{"p2"})),("n",ji(s as u32))]))))]))
    }
}
#[cfg(test)]mod transport_tests{use super::*;
    #[test]fn raw_request_preview_entry_readonly_and_invalid_history(){unsafe{
        let pool=ppv_new(1);assert_eq!(ppv_reset(pool,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0),0);
        let e=(&*pool).envs[0].as_ref().unwrap();let old=e.clone();let request=e.transport().unwrap();
        assert_eq!(e,&old);assert_eq!(request.get("requests").arr()[0].get("teamPreview"),&J::Bool(true));
        assert_eq!(request.get("requests").arr()[0].get("side").get("pokemon").arr().len(),6);
        assert_eq!(ppv_select(pool,0,[0,1,2,3,0,1,2,3].as_ptr(),0),0);
        let e=(&*pool).envs[0].as_ref().unwrap();let old=e.clone();let request=e.transport().unwrap();assert_eq!(e,&old);
        assert_eq!(request.get("requests").arr()[0].get("side").get("pokemon").arr().len(),4);
        let mut e=e.clone();e.journal_valid=false;assert_eq!(e.transport(),Err(3));ppv_free(pool);
    }}
    #[test]fn wait_and_single_side_cancellation_are_distinct(){unsafe{
        let pool=ppv_new(1);ppv_reset(pool,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);ppv_select(pool,0,[0,1,2,3,0,1,2,3].as_ptr(),0);
        let mut e=(&*pool).envs[0].as_ref().unwrap().clone();ppv_free(pool);
        let b=e.battle.as_mut().unwrap();b.core.state.roster.phase=2;b.force=[1,0,0,0];let j=e.transport().unwrap();
        assert_eq!(j.get("requests").arr()[0].get("noCancel"),&J::Bool(true));assert_eq!(j.get("requests").arr()[1].get("wait"),&J::Bool(true));
        assert_eq!(j.get("requests").arr()[1].get("noCancel"),&J::Null);
    }}
    #[test]fn details_resolve_mega_labels_and_level_hundred(){unsafe{
        let pool=ppv_new(1);ppv_reset(pool,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);ppv_select(pool,0,[0,1,2,3,0,1,2,3].as_ptr(),0);
        let mut e=(&*pool).envs[0].as_ref().unwrap().clone();ppv_free(pool);
        let u=(0..12).find(|&u|{let s=e.state.sets[u];e.battle.as_ref().unwrap().core.state.roster.brought.contains(&(u as i32))&&mega_form(s.species,s.item).is_some()}).unwrap();
        let s=e.state.sets[u];let species=mega_form(s.species,s.item).unwrap().0;e.battle.as_mut().unwrap().core.state.roster.mons[u].species=species;
        e.state.sets[u].level=100;let details=e.transport_details(u);assert!(details.starts_with(jr_name(0,species)));assert!(!details.contains("L100"));
    }}
}
