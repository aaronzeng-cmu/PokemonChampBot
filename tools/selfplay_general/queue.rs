// Complete typed pending actions, original references and full Move metadata.
include!("queue_dex.rs");
fn qt(t:&str)->J{jo([("t",js(t))])}
fn qstr(v:&str)->J{jo([("t",js("string")),("v",js(v))])}
fn qnum(v:impl Into<i64>)->J{jo([("t",js("number")),("v",js(&v.into().to_string()))])}
fn qbool(v:bool)->J{jo([("t",js("boolean")),("v",J::Bool(v))])}
fn qref(t:&str,v:u32)->J{jo([("t",js(t)),("v",ji(v))])}
fn qobj(v:J)->J{jo([("t",js("object")),("p",js("Object")),("v",v)])}
impl PreviewEnv {
    fn queue_state(&self)->Result<J,u32>{
        if self.battle.is_some()&&!self.journal_valid{return Err(3);}
        let actions=match &self.battle{
            None=>ja([qobj(jo([("choice",qstr("start")),("order",qnum(2)),("speed",qnum(1))]))]),
            Some(b)=>{let c=&b.core;let mut xs=Vec::new();for a in &b.queue{
                if a.kind==5{xs.push(qobj(jo([("choice",qstr("residual")),("order",qnum(300)),("speed",qnum(1))])));continue;}
                if a.kind!=1{return Err(3);}let m=b.move_id(a);let mut movement=q_move(m)?;movement.object().get_mut("v").unwrap().put("priority",qnum(a.priority));
                let original=c.callbacks.original_targets[a.uid as usize];
                let mut v=jo([("choice",qstr("move")),("pokemon",qref("pokemon",a.uid)),("targetLoc",qnum(a.choice.target)),
                    ("moveid",qstr(bd_id(4,m))),("side",qref("side",a.slot/2)),("move",movement),("order",qnum(200)),
                    ("fractionalPriority",qnum(0)),("originalTarget",if original>=0{qref("pokemon",original as u32)}else{qt("null")}),
                    ("priority",qnum(a.priority)),("speed",qnum(a.speed))]);
                if a.choice.slot!=4{for (key,value) in [("moveSlot",qnum(a.choice.slot)),("mega",qbool(a.choice.mega!=0)),
                    ("megax",qbool(false)),("megay",qbool(false)),("zmove",qt("undefined")),("maxMove",qt("undefined")),("terastallize",qt("undefined"))]{v.put(key,value);}}
                xs.push(qobj(v));
            }J::Array(xs)}
        };Ok(jo([("schema",js("native-queue-v1")),("battle",ji(0)),("actions",actions)]))
    }
}
#[cfg(test)]mod queue_tests{use super::*;
 fn env()->PreviewEnv{unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);let e=(&*p).envs[0].as_ref().unwrap().clone();ppv_free(p);e}}
 #[test]fn preview_start_queue_and_full_exports_are_readonly(){let e=env();let old=e.clone();let v=e.queue_state().unwrap();assert_eq!(e,old);assert_eq!(v.get("actions").arr()[0].get("v").get("choice"),&qstr("start"));}
 #[test]fn undefined_and_null_are_distinct_and_patch_rejects(){assert_ne!(qt("undefined"),qt("null"));let mut e=env();unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);e=(&*p).envs[0].as_ref().unwrap().clone();ppv_free(p);}e.journal_valid=false;let old=e.clone();assert_eq!(e.queue_state(),Err(3));assert_eq!(e,old);}
 #[test]fn full_move_keeps_callbacks_and_unknown_ids_reject(){let v=q_move(M_PROTECT).unwrap();assert_eq!(v.get("v").get("id"),&qstr("protect"));assert_eq!(v.get("v").get("onPrepareHit").get("t"),&js("function"));assert_eq!(q_move(u32::MAX),Err(3));}
 #[test]fn structural_struggle_omits_ordinary_slot_and_mechanic_fields(){unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);
  let e=(&mut *p).envs[0].as_mut().unwrap();let b=e.battle.as_mut().unwrap();let uid=b.core.state.roster.active[0] as u32;b.core.callbacks.original_targets[uid as usize]=b.core.state.roster.active[2];
  b.queue.push(Pending{kind:1,slot:0,uid,choice:BattleChoice{kind:1,slot:4,target:1,mega:0},speed:77,priority:0});let old=e.clone();let v=e.queue_state().unwrap();assert_eq!(e,&old);
  let a=v.get("actions").arr()[0].get("v");assert_eq!(a.get("moveid"),&qstr("struggle"));if let J::Object(xs)=a{assert!(!xs.contains_key("moveSlot"));assert!(!xs.contains_key("mega"));assert!(!xs.contains_key("zmove"));}else{panic!("object required");}ppv_free(p);}}
}
