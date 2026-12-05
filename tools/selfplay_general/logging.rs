// Exact raw protocol with the explicitly excluded wall-clock fields normalized.
impl PreviewEnv {
    fn logging_preview(&self)->Vec<String>{
        let mut lines=log_prefix();
        for u in 0..12{lines.push(format!("|poke|p{}|{}|",u/6+1,self.details(u)));}
        lines.extend(log_suffix());
        if self.state.mode==1{for side in 0..2{
            let sets:Vec<_>=(side*6..side*6+6).map(|u|{
                let index=DISPATCH_SETS.iter().position(|s|*s==self.state.sets[u]).unwrap();
                let mut fields=log_sheet(index);fields[7]=gender_name(self.state.genders[u]).into();fields.join("|")
            }).collect();lines.push(format!("|showteam|p{}|{}",side+1,sets.join("]")));
        }}lines
    }
    fn logging_entry_field(&self,s:&str)->String{
        let mut value=s.to_string();
        for u in 0..12{let alias=if u<6{format!("r{}",u)}else{format!("seen{}",self.journal_aliases[0][u])};
            if u>=6&&self.journal_aliases[0][u]<0{continue;}
            for (slot,letter) in [("0","a"),("1","b"),("","")]{
                value=value.replace(&format!("{}{}:{}",if u<6{"ally"}else{"foe"},slot,alias),&format!("p{}{}: r{}",u/6+1,letter,u%6));
            }
        }value
    }
    fn logging_arg(&self,a:&JournalArg,secret:bool)->String{match a{
        JournalArg::Text(s)=>s.clone(),
        JournalArg::Pokemon(u,slot)=>format!("p{}{}: r{}",u/6+1,slot.map(|s|if s%2==0{"a"}else{"b"}).unwrap_or(""),u%6),
        JournalArg::Of(u,slot)=>format!("[of] {}",self.logging_arg(&JournalArg::Pokemon(*u,*slot),secret)),
        JournalArg::Health(_,hp,max,status)=>journal_health(secret,*hp,*max,*status),
        JournalArg::Details(u,species,level)=>{let g=gender_name(self.state.genders[*u]);format!("{}{}{}",jr_name(0,*species),if *level==100{String::new()}else{format!(", L{}",level)},if g.is_empty(){String::new()}else{format!(", {}",g)})},
        JournalArg::Side(s)=>format!("p{}",s+1),
    }}
    fn logging_state(&self)->Result<J,u32>{
        if self.battle.is_some()&&!self.journal_valid{return Err(3);}
        let mut lines=self.logging_preview();let mut sent=0usize;
        if let Some(b)=&self.battle{
            if self.logging_entry_cursor>b.core.journal.len(){return Err(3);}
            lines.extend(log_entry_prefix());
            let a=self.entry_public[0].as_ref().ok_or(3u32)?.get("events").arr();
            let z=self.entry_public[1].as_ref().ok_or(3u32)?.get("events").arr();
            for i in 12..a.len(){let kind=a[i].get("type").text();let xs=a[i].get("fields").arr();
                let fields:Vec<_>=xs.iter().map(|v|self.logging_entry_field(v.text())).collect();
                if kind=="switch"{let side=if fields[0].starts_with("p1"){0}else{1};
                    let exact=if side==0{&a[i]}else{&z[i]};let shared=if side==0{&z[i]}else{&a[i]};
                    let mut private=fields.clone();private[2]=exact.get("fields").arr()[2].text().into();
                    let mut public=fields;public[2]=shared.get("fields").arr()[2].text().into();
                    lines.push(format!("|split|p{}",side+1));lines.push(format!("|{}|{}",kind,private.join("|")));lines.push(format!("|{}|{}",kind,public.join("|")));
                }else{lines.push(format!("|{}{}",kind,if fields.is_empty(){String::new()}else{format!("|{}",fields.join("|"))}));}
            }
            let mut submission_start=self.logging_preview().len();
            for ev in &b.core.journal[self.logging_entry_cursor..]{
                if ev.kind=="@commit"{
                    if lines.len()-submission_start>450{return Err(3);}
                    if lines.len()-sent>500{sent=lines.len();}submission_start=lines.len();
                    lines.extend(["|".into(),"|t:|<wall-clock>".into()]);continue;
                }
                if ev.kind=="@blank"{lines.push("|".into());continue;}
                if ev.kind=="@message"||ev.kind=="@bigerror"{lines.push(format!("|{}|{}",if ev.kind=="@message"{"message"}else{"bigerror"},self.logging_arg(&ev.fields[0],true)));continue;}
                let side=ev.fields.iter().find_map(|a|if let JournalArg::Health(u,_,_,_)=a{Some(u/6)}else{None});
                let render=|secret|{let fs:Vec<_>=ev.fields.iter().map(|a|self.logging_arg(a,secret)).collect();format!("|{}{}",ev.kind,if fs.is_empty(){String::new()}else{format!("|{}",fs.join("|"))})};
                if let Some(s)=side{lines.push(format!("|split|p{}",s+1));lines.push(render(true));lines.push(render(false));}else{lines.push(render(true));}
            }
            if lines.len()-submission_start>450{return Err(3);}if lines.len()-sent>500{sent=lines.len();}
        }
        Ok(jo([("schema",js("native-logging-v1")),("lines",ja(lines.iter().map(|s|js(s)))),("sent_log_pos",ji(sent as u32))]))
    }
}
#[cfg(test)]mod logging_tests{use super::*;
 fn env(selected:bool)->PreviewEnv{unsafe{let p=ppv_new(1);assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0),0);
  if selected{assert_eq!(ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0),0);}let e=(&*p).envs[0].as_ref().unwrap().clone();ppv_free(p);e}}
 #[test]fn raw_preview_and_static_exports_are_readonly_and_utf8(){let e=env(false);let old=e.clone();let v=e.logging_state().unwrap();assert_eq!(e,old);
  assert_eq!(v.get("sent_log_pos").int(),0);assert_eq!(v.get("lines").arr().iter().filter(|s|s.text().starts_with("|poke|")).count(),12);
  assert!(v.get("lines").arr().iter().any(|s|s.text().contains("Pokémon")));assert_eq!(e.dependencies_state().unwrap().get("schema").text(),"native-dependencies-v1");}
 #[test]fn raw_health_disclosure_and_original_identity_are_distinct(){let e=env(true);let arg=JournalArg::Health(0,41,200,1);
  assert_eq!(e.logging_arg(&arg,true),"41/200 brn");assert_eq!(e.logging_arg(&arg,false),"20/100y brn");
  assert_eq!(e.logging_arg(&JournalArg::Pokemon(8,Some(3)),true),"p2b: r2");}
 #[test]fn entry_cursor_is_owned_and_invalid_history_rejects(){let mut e=env(true);let old=e.clone();assert!(e.logging_state().is_ok());assert_eq!(e,old);
  e.logging_entry_cursor=usize::MAX;assert_eq!(e.logging_state(),Err(3));assert_ne!(e,old);assert!(old.logging_state().is_ok());
  let mut e=old;e.journal_valid=false;assert_eq!(e.logging_state(),Err(3));assert_eq!(e.dependencies_state(),Err(3));}
 #[test]fn raw_control_records_do_not_enter_public_knowledge(){let mut e=env(true);let before=e.public_events.clone();
  e.battle.as_mut().unwrap().core.je("@commit",vec![]);e.battle.as_mut().unwrap().core.je("@blank",vec![]);e.journal_sync();assert_eq!(e.public_events,before);}
 #[test]fn structural_high_turn_warning_and_tie_match_source_threshold(){let mut e=env(true);let b=e.battle.as_mut().unwrap();b.core.state.roster.turn=999;b.queue.clear();
  b.advance().unwrap();assert_eq!(b.core.state.roster.turn,1000);assert!(b.core.journal.iter().any(|ev|ev.kind=="@bigerror"));assert_eq!(b.core.state.roster.phase,1);
  b.advance().unwrap();assert_eq!(b.core.state.roster.turn,1001);assert_eq!(b.core.state.roster.phase,4);assert_eq!(b.winner,2);assert_eq!(b.core.journal.last().unwrap().kind,"tie");
  e.journal_sync();assert_eq!(e.public_events[0].last().unwrap().get("turn").int(),1000);assert_eq!(e.control().unwrap().get("mid_turn"),&J::Bool(false));assert_eq!(e.callback_json().unwrap().get("mid_turn"),&J::Bool(false));}
}
