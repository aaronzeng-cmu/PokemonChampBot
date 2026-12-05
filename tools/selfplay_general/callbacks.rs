// Native callback metadata, created by the actual lifecycle, diagnostic only.
fn cb_empty()->J{jo([("id",js("")),("effectOrder",ji(0))])}
fn cb_effect(id:&str,target:Option<usize>,order:u32)->J{
    let mut v=jo([("id",js(id)),("effectOrder",ji(order))]);
    if let Some(u)=target{v.object().insert("target".into(),ji(u as u32));}v
}
#[derive(Clone,Debug,PartialEq)]
struct CallbackMon {started:bool,ability:J,item:J,status:J,volatiles:BTreeMap<String,J>}
#[derive(Clone,Debug,PartialEq)]
struct CallbackState {next_order:u32,mons:[CallbackMon;12],terrain:J,original_targets:[i32;12],move_source:Option<usize>}
impl CallbackState {
    fn new(r:&RosterState)->Self{
        let mut value=Self{next_order:0,mons:std::array::from_fn(|u|CallbackMon{started:false,
            ability:cb_effect(bd_id(2,r.mons[u].ability),Some(u),0),item:cb_effect(bd_id(1,r.mons[u].item),Some(u),0),
            status:cb_empty(),volatiles:BTreeMap::new()}),terrain:cb_empty(),original_targets:[-1;12],move_source:None};
        for &u in &r.active{if u>=0{let u=u as usize;
            let order=value.next_order;value.next_order+=1;value.mons[u].ability=cb_effect(bd_id(2,r.mons[u].ability),Some(u),order);
            let order=if r.mons[u].item!=0 {let n=value.next_order;value.next_order+=1;n}else{0};
            value.mons[u].item=cb_effect(bd_id(1,r.mons[u].item),Some(u),order);
        }}value
    }
    fn clear(&mut self,u:usize){self.mons[u].started=false;self.mons[u].volatiles.clear();}
}
impl Dispatch {
    fn callback_before_target(&self,slot:usize,kind:u32,loc:i32,draw:u32)->Option<usize>{
        let active=&self.state.roster.active;let u=active[slot] as usize;
        if matches!(kind,5|8|11|12){return Some(u);}
        let selected=if loc>0{Some((1-slot/2)*2+loc as usize-1)}else if loc<0{Some(slot/2*2+(-loc) as usize-1)}else{None};
        if kind!=13{if let Some(t)=selected{if valid_target(slot,t,kind){
            if self.mon(active[t] as usize).hp>0{return Some(active[t] as usize);}
            if t/2==slot/2{return Some(if kind==4{u}else{active[t] as usize});}
        }}}
        if kind==4{return Some(u);}if kind==3{return (self.mon(active[slot^1] as usize).hp>0).then_some(active[slot^1] as usize);}
        let foes:Vec<_>=(0..4).filter(|&t|t/2!=slot/2&&self.mon(active[t] as usize).hp>0).collect();
        let t=if foes.is_empty(){(1-slot/2)*2}else{foes[uniform(draw,foes.len() as u32) as usize]};Some(active[t] as usize)
    }
    fn callback_slot(&self,u:usize)->String{
        let slot=self.state.roster.active.iter().position(|&x|x==u as i32).expect("callback source must be active");
        format!("p{}{}",slot/2+1,if slot%2==0{'a'}else{'b'})
    }
    fn callback_switch(&mut self,u:usize){
        let p=self.mon(u);let order=self.callbacks.next_order;self.callbacks.next_order+=1;
        self.callbacks.mons[u].ability=cb_effect(bd_id(2,p.ability),Some(u),order);
        let order=if p.item!=0{let n=self.callbacks.next_order;self.callbacks.next_order+=1;n}else{0};
        self.callbacks.mons[u].item=cb_effect(bd_id(1,p.item),Some(u),order);
    }
    fn callback_original(&mut self,a:&Pending){if a.kind!=1{return;}
        let slot=a.slot as usize;let loc=a.choice.target;
        self.callbacks.original_targets[a.uid as usize]=if loc==0{-1}else{
            let side=if loc>0{1-slot/2}else{slot/2};self.state.roster.active[side*2+loc.unsigned_abs() as usize-1]};
    }
    fn callback_volatile(&mut self,s:usize,t:usize,id:&str,m:u32){
        if self.callbacks.mons[t].volatiles.contains_key(id){return;}
        let order=self.callbacks.next_order;self.callbacks.next_order+=1;
        let mut v=cb_effect(id,Some(t),order);let slot=self.callback_slot(s);let o=v.object();
        o.insert("name".into(),js(if id=="protect"{"Protect"}else{id}));o.insert("source".into(),ji(s as u32));
        o.insert("sourceSlot".into(),js(&slot));o.insert("sourceEffect".into(),js(bd_id(4,m)));
        o.insert("duration".into(),ji(if id=="stall"{2}else{1}));
        self.callbacks.mons[t].volatiles.insert(id.into(),v);
    }
    fn callback_event(&mut self,kind:u32,s:usize,t:usize,value:i32,_detail:u32){match kind{
        1=>self.callbacks.move_source=Some(s),
        5=>{let id=status_name(value as u32);let order=if value!=0{let n=self.callbacks.next_order;self.callbacks.next_order+=1;n}else{0};
            let mut v=cb_effect(id,Some(t),order);v.object().insert("source".into(),ji(if value==0{self.callbacks.move_source.unwrap_or(t)}else{s} as u32));
            if value==6{v.object().insert("startTime".into(),ji(3));}
            self.callbacks.mons[t].status=v;
        },
        7=>self.callbacks.mons[t].item=cb_effect("",Some(t),0),
        11=>{self.callback_volatile(s,t,"protect",M_PROTECT);self.callback_volatile(s,t,"stall",M_PROTECT);},
        12=>{self.callbacks.terrain=jo([("id",js("grassyterrain")),("source",ji(s as u32)),("sourceSlot",js(&self.callback_slot(s))),("duration",ji(5)),("effectOrder",ji(0))]);},
        20=>{let n=self.callbacks.next_order;self.callbacks.next_order+=1;self.callbacks.mons[t].ability=cb_effect(&pk_id(jr_name(2,self.mon(t).ability)),Some(t),n);},
        _=>{},
    }}
}
impl PreviewEnv {
    fn callback_json(&self)->Result<J,u32>{
        if !self.journal_valid{return Err(3);}let b=self.battle.as_ref().ok_or(4u32)?;let c=&b.core;let r=&c.state.roster;
        let mons=ja((0..12).map(|u|{if !r.brought.contains(&(u as i32)){return J::Null;}
            let m=&c.callbacks.mons[u];let p=c.mon(u);let mut status=m.status.clone();
            if let J::Str(id)=&status.object()["id"]{if id=="frz"{status.object().insert("time".into(),ji(p.status_turns));}}
            let mut vs=m.volatiles.clone();for (id,v) in &mut vs{let o=v.object();
                if id=="stall"{o.insert("duration".into(),ji(p.stall_turn));o.insert("counter".into(),ji(p.stall_counter));}}
            jo([("started",J::Bool(m.started)),("ability",m.ability.clone()),("item",m.item.clone()),("status",status),
                // Pokemon.speciesState is constructed once, including through permanent forme changes.
                ("species",cb_effect(pv_id(0,self.state.sets[u].species),None,0)),("volatiles",J::Object(vs))])
        }));
        let queue=ja(b.queue.iter().map(|a|{let movement=a.kind==1;let actor=a.kind!=5;let p=c.mon(a.uid as usize);
            jo([("kind",ji(a.kind)),("order",ji(NativeBattle::order(a))),
                ("uid",if actor{ji(a.uid)}else{J::Null}),("side",if actor{ji(a.slot/2)}else{J::Null}),
                ("move",if movement{js(bd_id(4,if a.choice.slot==4{M_STRUGGLE}else{p.moves[a.choice.slot as usize]}))}else{J::Null}),
                ("move_slot",if movement&&a.choice.slot!=4{ji(a.choice.slot)}else{J::Null}),
                ("original_target",if movement&&c.callbacks.original_targets[a.uid as usize]>=0{ji(c.callbacks.original_targets[a.uid as usize])}else{J::Null}),
                ("target_loc",ji(if movement{a.choice.target}else{0})),("mega",J::Bool(movement&&a.choice.mega!=0)),
                ("fractional_priority",ji(0)),("sub_order",ji(0)),("effect_order",ji(0)),
                ("source_effect",J::Null),
                ("switch_target",if a.kind==2||a.kind==6{ji((a.slot/2)*6+a.choice.slot)}else{J::Null}),
                ("priority",ji(a.priority)),("speed",ji(if a.kind==5&&a.speed==0{1}else{a.speed}))])
        }));
        let mut terrain=c.callbacks.terrain.clone();if r.terrain!=0{terrain.object().insert("duration".into(),ji(r.terrain_turns));}
        Ok(jo([("schema",js("native-callback-metadata-v1")),("effect_order",ji(c.callbacks.next_order)),
            ("mons",mons),("terrain",terrain),("queue",queue),("mid_turn",J::Bool(r.phase!=1)),("residual_completed",J::Bool(b.residual_done))]))
    }
}
#[cfg(test)]mod callback_tests{use super::*;
    #[test]fn effect_origins_keep_the_slot_at_creation(){unsafe{
        let p=ppv_new(1);let seed=[1,2,3,4];ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,0);ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);
        let c=&mut (&mut *p).envs[0].as_mut().unwrap().battle.as_mut().unwrap().core;c.callback_volatile(0,6,"flinch",M_FAKE_OUT);
        let old=c.callbacks.mons[6].volatiles["flinch"].clone();c.state.roster.active.swap(0,1);
        assert_eq!(c.callbacks.mons[6].volatiles["flinch"],old);if let J::Object(o)=old{assert_eq!(o["sourceSlot"],js("p1a"));}else{panic!("object expected");}ppv_free(p);
    }}
}

#[cfg(test)]mod callback_retention_tests{use super::*;
    fn core()->Dispatch{unsafe{let p=pb_new(1);pb_reset(p,0,DISPATCH_SETS.as_ptr(),[0,1,2,3,0,1,2,3].as_ptr(),42);let c=(&*p).envs[0].as_ref().unwrap().core.clone();pb_free(p);c}}
    #[test]fn restarting_stall_keeps_its_creation_order(){let mut c=core();let n=c.callbacks.next_order;
        c.callback_volatile(0,0,"protect",M_PROTECT);c.callback_volatile(0,0,"stall",M_PROTECT);
        let stall=c.callbacks.mons[0].volatiles["stall"].clone();c.callbacks.mons[0].volatiles.remove("protect");
        c.callback_volatile(0,0,"protect",M_PROTECT);c.callback_volatile(0,0,"stall",M_PROTECT);
        assert_eq!(c.callbacks.next_order,n+3);assert_eq!(c.callbacks.mons[0].volatiles["stall"],stall);
    }
    #[test]fn callback_snapshot_preserves_order_origins_and_original_targets(){let mut c=core();c.callback_volatile(0,6,"flinch",M_FAKE_OUT);
        c.callbacks.original_targets[0]=6;let old=c.clone();let mut next=c.clone();next.callbacks.clear(6);next.callbacks.original_targets[0]=7;
        assert_eq!(c,old);assert_ne!(next,old);next=old.clone();assert_eq!(next,old);
    }
    #[test]fn natural_thaw_retains_before_move_target_as_source(){let mut c=core();
        assert_eq!(c.callback_before_target(0,0,2,0),Some(7));
        c.callbacks.move_source=c.callback_before_target(0,0,2,0);c.callback_event(5,0,0,0,6);
        assert_eq!(c.callbacks.mons[0].status.object()["source"],ji(7));
        c.state.roster.mons[7].hp=0;assert_eq!(c.callback_before_target(0,0,2,0),Some(6));
        assert_eq!(c.callback_before_target(0,0,-2,0),Some(1));
        c.state.roster.mons[1].hp=0;assert_eq!(c.callback_before_target(0,0,-2,0),Some(1));
    }
}
