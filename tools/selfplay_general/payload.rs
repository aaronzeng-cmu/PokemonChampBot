// Independent complete source sets and supported canonical effect/move payloads.
include!("payload_dex.rs");
impl PreviewEnv {
    fn payload_set(&self,u:usize)->J {
        let s=self.state.sets[u];let mut set=jo([("name",js(&format!("r{}",u%6))),("species",js(pv_name(0,s.species))),
            ("item",js(pv_name(1,s.item))),("ability",js(pv_name(2,s.ability))),("nature",js(pv_name(3,s.nature))),
            ("moves",ja(s.moves.map(|m|js(pv_name(4,m))))),("level",ji(s.level)),("evs",stat_j(s.points,true)),("ivs",stat_j(s.ivs,true))]);
        if s.gender!=0{set.put("gender",js(gender_name(s.gender)));}set
    }
    fn payload(&self)->Result<J,u32>{
        if self.battle.is_some()&&!self.journal_valid{return Err(3);}
        let callbacks=if self.battle.is_some(){Some(self.callback_json()?)}else{None};
        let mons=ja((0..12).map(|u|{
            if self.battle.as_ref().map(|b|!b.core.state.roster.brought.contains(&(u as i32))).unwrap_or(false){return J::Null;}
            let s=self.state.sets[u];let p=self.battle.as_ref().map(|b|b.core.mon(u)).unwrap_or_else(||initialize(&s));
            let slots=ja((0..4).map(|i|jo([("move",js(bd_name(4,p.moves[i]))),("id",js(bd_id(4,p.moves[i]))),
                ("pp",ji(p.pp[i])),("maxpp",ji(p.max_pp[i])),("target",js(target_name(dispatch_move(p.moves[i]).unwrap().target)))])));
            let effects=match &callbacks{
                Some(value)=>{let mut v=value.get("mons").arr()[u].clone();v.object().remove("started");v},
                None=>jo([("species",cb_effect(pv_id(0,s.species),None,0)),("ability",cb_effect(bd_id(2,s.ability),Some(u),0)),
                    ("item",cb_effect(bd_id(1,s.item),Some(u),0)),("status",cb_empty()),("volatiles",jo([]))])};
            jo([("set",self.payload_set(u)),("move_slots",slots),("effects",effects)])
        }));
        Ok(jo([("schema",js("native-payload-v1")),("teams",ja((0..2).map(|s|ja((s*6..s*6+6).map(|u|self.payload_set(u)))))),("mons",mons),
            ("effect_order",callbacks.as_ref().map(|v|v.get("effect_order").clone()).unwrap_or(ji(0))),
            ("terrain_id",js(if self.battle.as_ref().map(|b|b.core.state.roster.terrain!=0).unwrap_or(false){"grassyterrain"}else{""})),
            ("terrain",callbacks.as_ref().map(|v|v.get("terrain").clone()).unwrap_or_else(cb_empty)),
            ("format_data",jo([("id",js(PAYLOAD_FORMAT_ID)),("effectOrder",ji(0))]))]))
    }
}
#[cfg(test)]mod payload_tests{use super::*;
    fn env(selected:bool)->PreviewEnv{unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);
        if selected{ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);}let e=(&*p).envs[0].as_ref().unwrap().clone();ppv_free(p);e}}
    #[test]fn complete_sets_keep_omitted_members_and_exports_are_readonly(){for selected in [false,true]{let e=env(selected);let old=e.clone();let v=e.payload().unwrap();assert_eq!(e,old);
        assert_eq!(v.get("teams").arr()[0].arr().len(),6);assert_eq!(v.get("mons").arr().iter().filter(|m|**m!=J::Null).count(),if selected{8}else{12});}}
    #[test]fn pp_and_effect_payloads_change_without_policy_projection(){let mut e=env(true);let old=e.payload().unwrap();
        e.battle.as_mut().unwrap().core.state.roster.mons[0].pp[0]-=1;assert_ne!(e.payload().unwrap(),old);
        e.battle.as_mut().unwrap().core.callbacks.next_order+=1;assert_ne!(e.payload().unwrap().get("effect_order"),old.get("effect_order"));}
    #[test]fn patched_history_rejects_complete_payloads(){let mut e=env(true);e.journal_valid=false;assert_eq!(e.payload(),Err(3));}
}
