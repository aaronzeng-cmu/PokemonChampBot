// Native diagnostic turn executor. No actor API or training admissions.
// Same-module include of the sealed roster initializer and prepared kernels.
include!("dispatch_dex.rs");

#[repr(C)] #[derive(Clone,Copy,Debug,Default,PartialEq)]
pub struct TurnChoice { slot:u32, target:i32, flags:u32 }
#[repr(C)] #[derive(Clone,Copy,Debug,Default,PartialEq)]
pub struct DiagnosticPatch {
    uid:u32, hp:u32, status:u32, status_time:u32, stages:[i32;7], pp:[u32;4],
    active_move_actions:u32, stall_counter:u32, stall_duration:u32,
}
#[repr(C)] #[derive(Clone,Copy,Debug,Default,PartialEq)]
pub struct DispatchEvent { kind:u32, source:i32, target:i32, value:i32, detail:u32 }
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)]
pub struct DispatchState {
    roster:RosterState, active_move_actions:[u32;12], flinch:[u32;12],
    seed:u32, draw_counter:u32, terrain_source:i32, finished_turns:u32,
    action_order:[i32;4], action_count:u32,
}
#[derive(Clone,Debug,PartialEq)]
struct Dispatch {state:DispatchState, history:Vec<DispatchEvent>}
pub struct DispatchPool {envs:Vec<Option<Dispatch>>}
pub struct DispatchSnapshot {env:Dispatch}
#[derive(Clone,Copy)]
struct DispatchMove {target:u32,priority:i32,status:bool,contact:bool,sound:bool,protect:bool,thaws:bool,defrost:bool}

// Event kinds: 1 action, 2 PP, 3 damage, 4 heal, 5 status, 6 boost,
// 7 item consumed, 8 cant, 9 miss, 10 immunity, 11 protect, 12 terrain,
// 13 faint, 14 turn complete, 16 modified move type, 17 blocked recoil.
// Numeric history is trusted, not an actor view.
impl Dispatch {
    fn event(&mut self,kind:u32,source:usize,target:usize,value:i32,detail:u32) {
        self.history.push(DispatchEvent{kind,source:source as i32,target:target as i32,value,detail});
    }
    fn mon(&self,u:usize)->MonState {self.state.roster.mons[u]}
    fn word(&self,offset:u32)->u32 {
        pm_chance(self.state.seed,self.state.roster.turn,0,0,7,self.state.draw_counter+offset)
    }
    fn draw(&mut self,n:u32)->u32 {let v=uniform(self.word(0),n);self.state.draw_counter+=1;v}
    fn grounded(&self,u:usize)->bool {
        let p=self.mon(u);!p.types.contains(&T_FLYING) && p.ability!=A_LEVITATE
    }
    fn speed(&self,u:usize)->i32 {
        let p=self.mon(u);let v=stage(p.stats[5],p.stages[4]);
        (if p.status==2 {v/2}else{v}) as i32
    }
    fn living(&self)->Vec<usize> {
        self.state.roster.active.iter().filter_map(|&u|if u>=0&&self.mon(u as usize).hp>0 {Some(u as usize)}else{None}).collect()
    }
    fn no_speed_ties(&self)->Result<(),u32> {
        // The full pinned event system also shuffles otherwise inert Update
        // handlers. Tie coupling is not yet integrated into this dispatcher.
        let us=self.living();for (i,&u) in us.iter().enumerate() {
            if us[..i].iter().any(|&v|self.speed(u)==self.speed(v)) {return Err(3);}
        } Ok(())
    }
    fn heal(&mut self,u:usize,n:u32,detail:u32) {
        let p=self.mon(u);if p.hp==0{return;}let actual=n.min(p.max_hp-p.hp);
        if actual>0 {self.state.roster.mons[u].hp+=actual;self.event(4,u,u,actual as i32,detail);}
    }
    fn hurt(&mut self,s:usize,t:usize,n:u32,detail:u32,is_move:bool)->u32 {
        let p=self.mon(t);if p.hp==0{return 0;}let mut amount=n;
        if is_move && p.item==I_FOCUS_SASH && p.hp==p.max_hp && amount>=p.hp {
            self.state.roster.mons[t].item=0;self.event(7,t,t,0,I_FOCUS_SASH);amount=p.hp-1;
        }
        let actual=amount.min(p.hp);self.state.roster.mons[t].hp-=actual;
        if is_move {self.state.roster.mons[t].damage_this_turn+=actual;}
        self.event(3,s,t,actual as i32,detail);
        if self.mon(t).hp==0 {self.state.roster.mons[t].status=7;self.event(13,s,t,0,detail);}
        actual
    }
    fn boost(&mut self,s:usize,t:usize,changes:[i32;7],detail:u32) {
        if self.mon(t).hp==0{return;}
        let old=self.mon(t).stages;let mut lowered=false;
        for n in 0..7 {
            let v=(old[n]+changes[n]).clamp(-6,6);let delta=v-old[n];
            self.state.roster.mons[t].stages[n]=v;
            if delta!=0 {self.event(6,s,t,delta,(n as u32)<<24|detail);lowered|=delta<0;}
        }
        if lowered && s/6!=t/6 && self.mon(t).ability==A_COMPETITIVE {
            let mut c=[0;7];c[2]=2;self.boost(t,t,c,A_COMPETITIVE);
        }
    }
    fn set_status(&mut self,s:usize,t:usize,status:u32,detail:u32) {
        let p=self.mon(t);
        if p.hp==0||p.status!=0{return;}
        let immune=match status {
            1=>p.types.contains(&T_FIRE),2=>p.types.contains(&T_ELECTRIC),
            6=>p.types.contains(&T_ICE),_=>true,
        };
        if immune {return;}
        self.state.roster.mons[t].status=status;self.state.roster.mons[t].status_turns=if status==6{3}else{0};
        self.event(5,s,t,status as i32,detail);
    }
    fn cure(&mut self,u:usize,detail:u32) {
        self.state.roster.mons[u].status=0;self.state.roster.mons[u].status_turns=0;self.event(5,u,u,0,detail);
    }
    fn update(&mut self) {
        let mut us=self.living();us.sort_by_key(|&u|-self.speed(u));
        for u in us {let p=self.mon(u);
            if p.item==I_SITRUS_BERRY && p.hp*2<=p.max_hp {
                self.state.roster.mons[u].item=0;self.event(7,u,u,0,I_SITRUS_BERRY);
                self.heal(u,p.max_hp/4,I_SITRUS_BERRY);
            }
        }
    }
    fn faint_cleanup(&mut self) {
        for u in 0..12 {if self.mon(u).hp==0 {
            let p=&mut self.state.roster.mons[u];p.stages=[0;7];p.protect=0;p.stall_counter=0;p.stall_turn=0;p.status_turns=0;
            self.state.flinch[u]=0;
        }}
    }
    fn entry(&mut self)->Result<(),u32> {
        self.no_speed_ties()?;
        let mut us=self.living();us.sort_by_key(|&u|-self.speed(u));
        for u in us {
            self.state.roster.mons[u].ability_started=1;
            self.state.roster.mons[u].item_started=1;
            match self.mon(u).ability {
                A_GRASSY_SURGE=>if self.state.roster.terrain==0 {
                    self.state.roster.terrain=1;self.state.roster.terrain_turns=5;
                    self.state.terrain_source=u as i32;self.event(12,u,u,5,1);
                },
                A_INTIMIDATE=>{
                    let foes:Vec<_>=self.living().into_iter().filter(|&v|v/6!=u/6).collect();
                    for t in foes {let mut c=[0;7];c[0]=-1;self.boost(u,t,c,A_INTIMIDATE);}
                },
                _=>{},
            }
        }self.update();Ok(())
    }
    fn priority(&self,u:usize,m:u32)->i32 {
        let mut p=dispatch_move(m).unwrap().priority;
        if m==M_GRASSY_GLIDE && self.state.roster.terrain==1 && self.grounded(u){p+=1;}p
    }
    fn sort_queue(&mut self,queue:&mut Vec<usize>,choices:&[TurnChoice;4])->Result<(),u32> {
        self.no_speed_ties()?;
        for &slot in queue.iter() {
            let u=self.state.roster.active[slot] as usize;let c=choices[slot];let m=self.mon(u).moves[c.slot as usize];
            let mut alive=std::array::from_fn(|s|(self.mon(self.state.roster.active[s] as usize).hp>0) as u32);
            alive[slot]=1; // getActionSpeed also resolves queued fainted objects.
            let ts=targets(&TargetInput{source:slot as u32,kind:dispatch_move(m).unwrap().target,target_loc:c.target,
                alive,draw:self.word(0),tracks_target:0,original_target:-1,redirects:[-1;4]})?;
            self.state.draw_counter+=ts.draws_used;
        }
        queue.sort_by_key(|&slot|{
            let u=self.state.roster.active[slot] as usize;let m=self.mon(u).moves[choices[slot].slot as usize];
            (-self.priority(u,m),-self.speed(u))
        });Ok(())
    }
    fn before_move(&mut self,u:usize,m:u32)->bool {
        self.state.active_move_actions[u]+=1;
        if self.mon(u).status==6 && !dispatch_move(m).unwrap().defrost {
            self.state.roster.mons[u].status_turns-=1;
            if self.mon(u).status_turns==0 || self.draw(4)==0 {self.cure(u,6);}
            else {self.event(8,u,u,6,m);return false;}
        }
        if self.state.flinch[u]!=0 {self.event(8,u,u,8,m);return false;}
        if self.mon(u).status==2 && self.draw(8)==0 {self.event(8,u,u,2,m);return false;}
        true
    }
    fn move_action(&mut self,slot:usize,c:TurnChoice,will_act:bool)->Result<(),u32> {
        let u=self.state.roster.active[slot] as usize;if self.mon(u).hp==0{return Ok(());}
        let m=self.mon(u).moves[c.slot as usize];let md=dispatch_move(m).ok_or(3u32)?;
        let data=move_data(m).ok_or(3u32)?;
        self.state.action_order[self.state.action_count as usize]=slot as i32;self.state.action_count+=1;
        self.event(1,u,u,slot as i32,m);
        // PS resolves the first target before BeforeMove, including a random
        // placeholder for spread moves even though their target list is known.
        let alive=std::array::from_fn(|s|(self.mon(self.state.roster.active[s] as usize).hp>0) as u32);
        let ts=targets(&TargetInput{source:slot as u32,kind:md.target,target_loc:c.target,alive,
            draw:self.word(0),tracks_target:0,original_target:-1,redirects:[-1;4]})?;
        self.state.draw_counter+=ts.draws_used;
        if !self.before_move(u,m){return Ok(());}
        self.state.roster.mons[u].pp[c.slot as usize]-=1;self.state.roster.mons[u].last_move=m;
        self.event(2,u,u,self.mon(u).pp[c.slot as usize] as i32,m);
        if self.mon(u).status==6 && md.defrost {self.cure(u,m);}
        if m==M_FAKE_OUT && self.state.active_move_actions[u]>1 {return Ok(());}
        if m==M_PROTECT {
            if !will_act {return Ok(());}
            let counter=self.mon(u).stall_counter;
            if counter>0 && self.draw(counter)!=0 {
                self.state.roster.mons[u].stall_counter=0;self.state.roster.mons[u].stall_turn=0;return Ok(());
            }
            self.state.roster.mons[u].protect=1;
            self.state.roster.mons[u].stall_counter=if counter==0{3}else{(counter*3).min(729)};
            self.state.roster.mons[u].stall_turn=2;self.event(11,u,u,1,m);return Ok(());
        }
        let mut hit=Vec::new();let mt=if md.sound&&self.mon(u).ability==A_LIQUID_VOICE {T_WATER}else{data.move_type};
        if mt!=data.move_type {self.event(16,u,u,mt as i32,m);}
        for n in 0..ts.count as usize {
            let t=self.state.roster.active[ts.slots[n] as usize] as usize;
            if (md.protect&&self.mon(t).protect!=0) || (md.status&&t!=u&&self.mon(t).ability==A_GOOD_AS_GOLD) {
                self.event(10,u,t,0,m);continue;
            }
            let immune=!md.status && (self.mon(t).types.iter().filter(|&&v|v!=0).any(|&v|TYPE_CHART[v as usize][mt as usize]==3)
                || (mt==T_GROUND&&!self.grounded(t)));
            if immune {self.event(10,u,t,0,m);continue;}
            let acc=accuracy(&AccuracyInput{move_id:m,accuracy_stage:self.mon(u).stages[5],evasion_stage:self.mon(t).stages[6],
                draw:self.word(0),force_hit:(self.mon(u).ability==A_NO_GUARD||self.mon(t).ability==A_NO_GUARD) as u32,..Default::default()})?;
            self.state.draw_counter+=acc.draws_used;
            if acc.hit!=0 {hit.push(t);}else{self.event(9,u,t,0,m);}
        }
        if hit.is_empty(){return Ok(());}
        if md.status {
            if data.heal[1]>0 {
                let p=self.mon(u);let out=hp_change(&HpInput{move_id:m,healing:1,hp:p.hp,max_hp:p.max_hp,..Default::default()})?;
                self.heal(u,out.requested,m);
            }
            self.boost(u,u,data.primary,m);return Ok(());
        }
        // Damage calculation for all surviving targets precedes spreadDamage.
        let mut damages=Vec::new();
        for &t in &hit {
            let critical=(self.draw(24)==0) as u32;let roll=self.draw(16);
            let p=self.mon(u);let q=self.mon(t);
            let mut bp=4096;
            if mt==T_GRASS && p.item==I_MIRACLE_SEED {bp=4915;}
            if mt==T_GRASS && self.state.roster.terrain==1 && self.grounded(u) {bp=(bp*5325+2048)/4096;}
            let at=if data.physical {1}else{3};let de=if data.physical {2}else{4};
            let out=damage(&DamageInput{move_id:m,level:p.level,attack:p.stats[at],defense:q.stats[de],
                attack_stage:p.stages[at-1],defense_stage:q.stages[de-1],attacker_types:p.types,defender_types:q.types,
                weight_hg:DISPATCH_WEIGHT[q.species as usize],burn:(p.status==1) as u32,critical,roll,spread:ts.spread,
                move_type:mt,bp_modifier:bp,final_modifier:if p.item==I_LIFE_ORB{5324}else{4096},..Default::default()})?;
            damages.push(out.damage);
        }
        let mut dealt=0;
        for (&t,&d) in hit.iter().zip(&damages) {dealt+=self.hurt(u,t,d,m,true);}
        if data.self_boosts.iter().any(|&v|v!=0) {self.draw(100);self.boost(u,u,data.self_boosts,m);}
        if data.secondary_chance>=0 {
            for &t in &hit {
                let triggered=self.draw(100)<data.secondary_chance as u32;
                if triggered&&self.mon(t).hp>0 {
                    self.boost(u,t,data.secondary_boosts,m);
                    if data.secondary_status>0 {self.set_status(u,t,data.secondary_status,m);}
                    if data.secondary_flinch>0 {self.state.flinch[t]=1;}
                }
            }
        }
        for &t in &hit {
            if md.contact&&self.mon(t).ability==A_STATIC&&self.draw(10)<3 {self.set_status(t,u,2,A_STATIC);}
            if self.mon(t).status==6 && (mt==T_FIRE||md.thaws) {self.cure(t,m);}
        }
        self.update();
        if data.recoil[1]>0 && dealt>0 {
            let p=self.mon(u);let out=hp_change(&HpInput{move_id:m,hp:p.hp,max_hp:p.max_hp,damage_dealt:dealt,..Default::default()})?;
            if p.ability==A_ROCK_HEAD {self.event(17,u,u,out.requested as i32,m);}
            else {self.hurt(u,u,out.requested,m,false);}
        }
        self.update();
        if self.mon(u).item==I_LIFE_ORB && hit.iter().any(|&t|t!=u) {
            self.hurt(u,u,(self.mon(u).max_hp/10).max(1),I_LIFE_ORB,false);
        }
        Ok(())
    }
    fn residual(&mut self) {
        // Event order: terrain healing 5/2, Leftovers 5/4, poison 9,
        // burn 10, volatile duration expiry, terrain duration 27/7.
        let mut us=self.living();us.sort_by_key(|&u|-self.speed(u));
        // Residual handler sorting happens before any callback. Duration-only
        // volatiles on the same mon tie (Condition subOrder 2); Fisher-Yates
        // consumes k-1 words even though these expiry callbacks commute here.
        for slot in 0..4 {let u=self.state.roster.active[slot] as usize;let p=self.mon(u);
            let count=(p.protect!=0) as u32+(p.stall_turn!=0) as u32+(self.state.flinch[u]!=0) as u32;
            for n in (2..=count).rev() {self.draw(n);}
        }
        if self.state.roster.terrain==1 {for &u in &us {if self.grounded(u) {self.heal(u,self.mon(u).max_hp/16,1);}}}
        for &u in &us {if self.mon(u).item==I_LEFTOVERS {self.heal(u,self.mon(u).max_hp/16,I_LEFTOVERS);}}
        for &u in &us {if self.mon(u).status==1 {self.hurt(u,u,(self.mon(u).max_hp/16).max(1),1,false);}}
        for &u in &us {
            self.state.roster.mons[u].protect=0;self.state.flinch[u]=0;
            if self.mon(u).stall_turn>0 {
                self.state.roster.mons[u].stall_turn-=1;
                if self.mon(u).stall_turn==0 {self.state.roster.mons[u].stall_counter=0;}
            }
        }
        if self.state.roster.terrain_turns>0 {self.state.roster.terrain_turns-=1;
            if self.state.roster.terrain_turns==0 {self.state.roster.terrain=0;self.state.terrain_source=-1;}}
        self.update();
    }
    fn turn(&mut self,choices:[TurnChoice;4],revision:u32)->Result<(),u32> {
        if self.state.roster.revision!=revision {return Err(6);}
        if self.state.roster.phase!=1 {return Err(4);}
        self.no_speed_ties()?;
        for (s,c) in choices.iter().enumerate() {
            if c.flags!=0 {return Err(3);} // Mega, switch, pass and Struggle have no ABI here.
            if c.slot>=4 || !(-2..=2).contains(&c.target) {return Err(2);}
            let u=self.state.roster.active[s] as usize;let p=self.mon(u);let m=p.moves[c.slot as usize];
            if dispatch_move(m).is_none()||m==M_PARTING_SHOT {return Err(3);}
            if p.hp==0||p.pp[c.slot as usize]==0||(m==M_FAKE_OUT&&self.state.active_move_actions[u]>0) {return Err(2);}
            let kind=dispatch_move(m).unwrap().target;
            if kind==0||kind==2 {
                let target=if c.target>0 {2-s/2*2+(c.target-1) as usize}
                    else if c.target<0 {s/2*2+(-c.target-1) as usize}else{return Err(2);};
                if target==s {return Err(2);}
            }else if c.target!=0 {return Err(2);}
        }
        self.state.action_order=[-1;4];self.state.action_count=0;self.state.draw_counter=0;
        for u in self.living() {self.state.roster.mons[u].damage_this_turn=0;}
        // resolveAction first assigns a placeholder target to targetLoc=0;
        // getActionSpeed then resolves it again. Spread categories still
        // choose randomly in getTarget even with that placeholder location.
        // Resolve and getActionSpeed are interleaved in original side order.
        let mut queue=vec![0,1,2,3];
        for slot in 0..4 {
            let u=self.state.roster.active[slot] as usize;let c=choices[slot];
            let kind=dispatch_move(self.mon(u).moves[c.slot as usize]).unwrap().target;
            if kind==6 {self.draw(2);}
            let mut single=vec![slot];self.sort_queue(&mut single,&choices)?;
        }
        queue.sort_by_key(|&slot|{
            let u=self.state.roster.active[slot] as usize;let m=self.mon(u).moves[choices[slot].slot as usize];
            (-self.priority(u,m),-self.speed(u))
        });
        self.update(); // automatic BeforeTurn action runs Update before moves
        // After the automatic BeforeTurn action, the pinned gen >=8 queue
        // refreshes every pending move's priority and target again.
        self.sort_queue(&mut queue,&choices)?;
        while !queue.is_empty() {
            let slot=queue.remove(0);
            if self.mon(self.state.roster.active[slot] as usize).hp==0 {continue;}
            self.move_action(slot,choices[slot],!queue.is_empty())?;
            self.faint_cleanup();
            self.update();if !queue.is_empty(){self.sort_queue(&mut queue,&choices)?;}
        }
        self.no_speed_ties()?;self.residual();self.faint_cleanup();self.state.finished_turns+=1;
        let needs_replacement=self.state.roster.active.iter().any(|&u|self.mon(u as usize).hp==0);
        if needs_replacement {self.state.roster.phase=2;} else {
            self.state.roster.turn+=1;for u in self.living(){self.state.roster.mons[u].active_turns+=1;}
        }
        self.state.roster.revision+=1;self.event(14,0,0,self.state.roster.turn as i32,needs_replacement as u32);
        Ok(())
    }
}

#[no_mangle] pub extern "C" fn pd_abi()->u32 {1}
#[no_mangle] pub extern "C" fn pd_size(kind:u32)->usize {match kind {
    0=>std::mem::size_of::<DispatchState>(),1=>std::mem::size_of::<TurnChoice>(),
    2=>std::mem::size_of::<DiagnosticPatch>(),3=>std::mem::size_of::<DispatchEvent>(),_=>0}}
#[no_mangle] pub extern "C" fn pd_new(width:usize)->*mut DispatchPool {
    if width==0||width>4096{return ptr::null_mut();}Box::into_raw(Box::new(DispatchPool{envs:vec![None;width]}))
}
#[no_mangle] pub unsafe extern "C" fn pd_free(p:*mut DispatchPool){if !p.is_null(){drop(Box::from_raw(p));}}
#[no_mangle] pub unsafe extern "C" fn pd_reset(p:*mut DispatchPool,index:usize,sets:*const SetInput,bring:*const u32,seed:u32)->u32 {
    if p.is_null()||sets.is_null()||bring.is_null()||index>=(&*p).envs.len(){return 1;}
    let inputs=std::slice::from_raw_parts(sets,12);let bring=std::slice::from_raw_parts(bring,8);
    if inputs!=DISPATCH_SETS || inputs.iter().any(|s|!valid(s)) {return 3;}
    for side in 0..2 {let xs=&bring[side*4..side*4+4];
        if xs.iter().enumerate().any(|(i,&v)|v>=6||xs[..i].contains(&v)){return 2;}}
    let mut roster=RosterState{mons:std::array::from_fn(|i|initialize(&inputs[i])),active:[-1;4],
        order:std::array::from_fn(|i|(i%6) as u32),brought:[-1;12],turn:1,phase:1,revision:0,mega_used:[0;2],
        terrain:0,terrain_turns:0,weather:0,weather_turns:0};
    for side in 0..2 {for n in 0..4 {let uid=side*6+bring[side*4+n] as usize;roster.brought[side*6+n]=uid as i32;
        if n<2 {roster.active[side*2+n]=uid as i32;roster.mons[uid].active_turns=1;}}}
    let mut env=Dispatch{state:DispatchState{roster,active_move_actions:[0;12],flinch:[0;12],seed,draw_counter:0,
        terrain_source:-1,finished_turns:0,action_order:[-1;4],action_count:0},history:Vec::new()};
    if let Err(e)=env.entry(){return e;}(&mut *p).envs[index]=Some(env);0
}
#[no_mangle] pub unsafe extern "C" fn pd_read(p:*const DispatchPool,index:usize,out:*mut DispatchState)->u32 {
    if p.is_null()||out.is_null()||index>=(&*p).envs.len(){return 1;}
    match &(&*p).envs[index] {Some(e)=>{ptr::write(out,e.state);0},None=>4}
}
#[no_mangle] pub unsafe extern "C" fn pd_patch(p:*mut DispatchPool,index:usize,patch:*const DiagnosticPatch)->u32 {
    if p.is_null()||patch.is_null()||index>=(&*p).envs.len(){return 1;}
    let c=*patch;let env=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
    if c.uid>=12||env.state.roster.phase!=1{return 2;}let u=c.uid as usize;let old=env.mon(u);
    if c.hp==0||c.hp>old.max_hp||![0,1,2,6].contains(&c.status)||
        (if c.status==6{!(1..=3).contains(&c.status_time)}else{c.status_time!=0})||c.stages.iter().any(|&v|!(-6..=6).contains(&v))||
        c.pp.iter().zip(old.max_pp).any(|(&a,b)|a>b)||c.active_move_actions>1000||
        ![0,3,9,27,81,243,729].contains(&c.stall_counter)||c.stall_duration>2||
        ((c.stall_counter==0)!=(c.stall_duration==0)) {return 2;}
    let mut next=env.clone();let mon=&mut next.state.roster.mons[u];
    mon.hp=c.hp;mon.status=c.status;mon.status_turns=c.status_time;mon.stages=c.stages;mon.pp=c.pp;
    mon.stall_counter=c.stall_counter;mon.stall_turn=c.stall_duration;
    next.state.active_move_actions[u]=c.active_move_actions;
    if let Err(e)=next.no_speed_ties(){return e;}*env=next;0
}
#[no_mangle] pub unsafe extern "C" fn pd_turn(p:*mut DispatchPool,index:usize,choices:*const TurnChoice,revision:u32)->u32 {
    if p.is_null()||choices.is_null()||index>=(&*p).envs.len(){return 1;}
    let env=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
    let cs=std::slice::from_raw_parts(choices,4);let mut next=env.clone();
    match next.turn([cs[0],cs[1],cs[2],cs[3]],revision){Ok(())=>{*env=next;0},Err(e)=>e}
}
#[no_mangle] pub unsafe extern "C" fn pd_history_len(p:*const DispatchPool,index:usize)->usize {
    if p.is_null()||index>=(&*p).envs.len(){return 0;}
    (&*p).envs[index].as_ref().map(|e|e.history.len()).unwrap_or(0)
}
#[no_mangle] pub unsafe extern "C" fn pd_history(p:*const DispatchPool,index:usize,out:*mut DispatchEvent,capacity:usize)->u32 {
    if p.is_null()||out.is_null()||index>=(&*p).envs.len(){return 1;}
    let env=match &(&*p).envs[index]{Some(e)=>e,None=>return 4};
    if capacity<env.history.len(){return 2;}ptr::copy_nonoverlapping(env.history.as_ptr(),out,env.history.len());0
}
#[no_mangle] pub unsafe extern "C" fn pd_snapshot(p:*const DispatchPool,index:usize)->*mut DispatchSnapshot {
    if p.is_null()||index>=(&*p).envs.len(){return ptr::null_mut();}
    (&*p).envs[index].as_ref().map(|env|Box::into_raw(Box::new(DispatchSnapshot{env:env.clone()}))).unwrap_or(ptr::null_mut())
}
#[no_mangle] pub unsafe extern "C" fn pd_restore(p:*mut DispatchPool,index:usize,s:*const DispatchSnapshot)->u32 {
    if p.is_null()||s.is_null()||index>=(&*p).envs.len(){return 1;}
    (&mut *p).envs[index]=Some((*s).env.clone());0
}
#[no_mangle] pub unsafe extern "C" fn pd_snapshot_free(s:*mut DispatchSnapshot){if !s.is_null(){drop(Box::from_raw(s));}}

#[cfg(test)] mod dispatch_tests {
    use super::*;
    #[test] fn invalid_choice_is_atomic_including_history(){unsafe{
        let p=pd_new(1);let sets=DISPATCH_SETS;let bring=[1,5,0,2,0,1,4,5];
        assert_eq!(pd_reset(p,0,sets.as_ptr(),bring.as_ptr(),42),0);
        let before=(&*p).envs[0].clone();let mut cs=[TurnChoice{slot:0,target:1,flags:0};4];cs[2].target=0;cs[3].flags=1;
        assert_eq!(pd_turn(p,0,cs.as_ptr(),0),3);assert_eq!((&*p).envs[0],before);pd_free(p);
    }}
    #[test] fn snapshot_owns_history_and_chance_state(){unsafe{
        let p=pd_new(1);let sets=DISPATCH_SETS;let bring=[1,5,0,2,0,1,4,5];
        assert_eq!(pd_reset(p,0,sets.as_ptr(),bring.as_ptr(),42),0);let snap=pd_snapshot(p,0);
        let before=(&*p).envs[0].clone();let e=(&mut *p).envs[0].as_mut().unwrap();
        e.state.draw_counter=999;e.history.clear();assert_eq!(pd_restore(p,0,snap),0);
        assert_eq!((&*p).envs[0],before);pd_snapshot_free(snap);pd_free(p);
    }}
}
