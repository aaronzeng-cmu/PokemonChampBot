// Opt-in output only. Battle decisions never read this owned trace.
impl Dispatch {
 fn dm_emit(&mut self,event:J){if let Some(xs)=&mut self.mechanic_audit{xs.push(event);}}
 fn dm_base(&self,kind:&str)->J{jo([("kind",js(kind)),("turn",ji(self.state.roster.turn)),("position",ji(self.gen5.words.len() as u32))])}
 fn dm_tw(&mut self,action:&str,side:usize,source:usize,duration:i64){
  if self.mechanic_audit.is_none(){return;}
  let mut e=self.dm_base("tailwind");e.put("action",js(action));e.put("side",ji(side as u32));e.put("source",ji(source as u32));e.put("duration",ji(duration));self.dm_emit(e);
 }
 fn dm_accuracy(&mut self,u:usize,t:usize,m:u32,out:AccuracyOutput){
  if self.mechanic_audit.is_none()||bd_id(4,m)!="highhorsepower"{return;}
  let mut e=self.dm_base("hh-accuracy");e.put("source",ji(u as u32));e.put("target",ji(t as u32));
  e.put("accuracy",if out.draws_used==0{J::Null}else{ji(out.accuracy)});e.put("forced",J::Bool(out.draws_used==0));
  e.put("hit",J::Bool(out.hit!=0));e.put("word",if out.draws_used==0{J::Null}else{ji(*self.gen5.words.last().unwrap())});
  e.put("source_accuracy_stage",ji(self.mon(u).stages[5]));e.put("target_evasion_stage",ji(self.mon(t).stages[6]));
  e.put("source_ability",js(bd_id(2,self.mon(u).ability)));e.put("target_ability",js(bd_id(2,self.mon(t).ability)));self.dm_emit(e);
 }
 fn dm_try(&mut self,u:usize,m:u32,mt:u32,targets:&[usize]){
  if self.mechanic_audit.is_none()||bd_id(4,m)!="hypervoice"||self.mon(u).ability!=A_AERILATE{return;}
  let mut e=self.dm_base("aerilate-try");e.put("source",ji(u as u32));e.put("move",js("hypervoice"));e.put("type",js(if mt==T_FLYING{"Flying"}else{"Normal"}));
  e.put("targets",ja(targets.iter().map(|&t|ji(t as u32))));e.put("protected",ja(targets.iter().map(|&t|J::Bool(self.mon(t).protect!=0))));
  e.put("tailwind",J::Bool(self.callbacks.sides[u/6].contains_key("tailwind")));self.dm_emit(e);
 }
 fn dm_power(&mut self,u:usize,t:usize,m:u32,mt:u32,bp:u32,actual_power:u32){
  if self.mechanic_audit.is_none()||bd_id(4,m)!="hypervoice"||self.mon(u).ability!=A_AERILATE{return;}
  let mut e=self.dm_base("aerilate-power");e.put("position",ji(self.gen5.words.len() as u32-1));
  e.put("source",ji(u as u32));e.put("target",ji(t as u32));e.put("move",js("hypervoice"));e.put("type",js(if mt==T_FLYING{"Flying"}else{"Normal"}));
  e.put("marker",J::Bool(bp==4915));e.put("base_power",ji(move_data(m).unwrap().power));e.put("modified_power",ji(actual_power));
  e.put("tailwind",J::Bool(self.callbacks.sides[u/6].contains_key("tailwind")));self.dm_emit(e);
 }
}
#[no_mangle]pub unsafe extern "C" fn pdm_enable(p:*mut PreviewPool,index:usize)->u32{
 if p.is_null()||index>=(&*p).envs.len(){return 1;}
 let e=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
 if !e.continuous||!e.journal_valid||e.state.revision!=1||e.battle.is_none(){return 2;}
 let c=&mut e.battle.as_mut().unwrap().core;if c.mechanic_audit.is_some(){return 2;}c.mechanic_audit=Some(vec![]);0
}
#[no_mangle]pub unsafe extern "C" fn pdm_json(p:*const PreviewPool,index:usize,out:*mut u8,capacity:usize,written:*mut usize)->u32{
 if p.is_null()||written.is_null()||index>=(&*p).envs.len(){return 1;}
 let e=match &(&*p).envs[index]{Some(e)=>e,None=>return 4};if !e.continuous||!e.journal_valid{return 3;}
 let c=match &e.battle{Some(b)=>&b.core,None=>return 4};let value=c.mechanic_audit.as_ref().map(|xs|ja(xs.clone())).unwrap_or(J::Null);let text=value.encode();
 ptr::write(written,text.len());if out.is_null(){return if capacity==0{0}else{1};}if capacity<text.len(){return 2;}ptr::copy_nonoverlapping(text.as_ptr(),out,text.len());0
}
#[cfg(test)]mod diversity_mechanic_audit_tests{use super::*;
 fn core()->Dispatch{unsafe{let p=pb_new(1);pb_reset(p,0,DISPATCH_SETS.as_ptr(),[0,1,2,3,0,1,2,3].as_ptr(),42);let c=(&*p).envs[0].as_ref().unwrap().core.clone();pb_free(p);c}}
 #[test]fn disabled_output_does_not_mutate(){let mut c=core();let old=c.clone();c.dm_tw("start",0,0,4);assert_eq!(c,old);}
 #[test]fn enabled_output_erases_from_mechanics_and_rng(){let mut c=core();c.mechanic_audit=Some(vec![]);let old=c.clone();c.dm_tw("start",0,0,4);assert_eq!(c.mechanic_audit.as_ref().unwrap().len(),1);c.mechanic_audit=old.mechanic_audit.clone();assert_eq!(c,old);}
 #[test]fn snapshots_own_event_containers(){let mut c=core();c.mechanic_audit=Some(vec![]);let saved=c.clone();c.dm_tw("start",0,0,4);assert!(saved.mechanic_audit.unwrap().is_empty());}
}
