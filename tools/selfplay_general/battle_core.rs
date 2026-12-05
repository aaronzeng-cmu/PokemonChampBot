// Native lifecycle move kernel, derived from the sealed diagnostic dispatcher.
// Admission remains closed; this kernel is private to battle_loop.rs.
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
        (if p.status==2 && p.hp>0 {v/2}else{v}) as i32
    }
    fn living(&self)->Vec<usize> {
        self.state.roster.active.iter().filter_map(|&u|if u>=0&&self.mon(u as usize).hp>0 {Some(u as usize)}else{None}).collect()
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
        if self.mon(t).hp==0 {self.event(13,s,t,0,detail);}
        actual
    }
    fn boost(&mut self,s:usize,t:usize,changes:[i32;7],detail:u32)->bool {
        if self.mon(t).hp==0{return false;}let mut success=false;
        // ChangeBoost/getCappedBoost caps the entire proposal before any
        // AfterEachBoost callback. Competitive can then change a later stat.
        let initial=self.mon(t).stages;
        let capped:[i32;7]=std::array::from_fn(|n|(initial[n]+changes[n]).clamp(-6,6)-initial[n]);
        for n in 0..7 {
            let old=self.mon(t).stages[n];let v=(old+capped[n]).clamp(-6,6);let delta=v-old;
            self.state.roster.mons[t].stages[n]=v;
            if delta!=0 {success=true;self.event(6,s,t,delta,(n as u32)<<24|detail);}
            if delta<0 && s/6!=t/6 && self.mon(t).ability==A_COMPETITIVE {
                let mut c=[0;7];c[2]=2;self.boost(t,t,c,A_COMPETITIVE);
            }
        }success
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
            let p=&mut self.state.roster.mons[u];p.stages=[0;7];p.protect=0;p.stall_counter=0;p.stall_turn=0;
            self.state.flinch[u]=0;
        }}
    }
    fn priority(&self,u:usize,m:u32)->i32 {
        let mut p=dispatch_move(m).unwrap().priority;
        if m==M_GRASSY_GLIDE && self.state.roster.terrain==1 && self.grounded(u){p+=1;}p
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
        let m=if c.slot==4 {M_STRUGGLE}else{self.mon(u).moves[c.slot as usize]};let md=dispatch_move(m).ok_or(3u32)?;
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
        if c.slot<4 {self.state.roster.mons[u].pp[c.slot as usize]-=1;self.event(2,u,u,self.mon(u).pp[c.slot as usize] as i32,m);}
        self.state.roster.mons[u].last_move=m;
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
        let mut hit=Vec::new();let mt=if m==M_STRUGGLE {0}else if md.sound&&self.mon(u).ability==A_LIQUID_VOICE {T_WATER}else{data.move_type};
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
            if m==M_PARTING_SHOT {
                let t=hit[0];
                let mut changes=[0;7];changes[0]=-1;changes[2]=-1;
                if self.boost(u,t,changes,m) {self.event(18,u,u,slot as i32,m);}
            }else{self.boost(u,u,data.primary,m);}return Ok(());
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
        if m==M_STRUGGLE {self.hurt(u,u,((self.mon(u).max_hp+2)/4).max(1),m,false);}
        self.update();
        if self.mon(u).item==I_LIFE_ORB && hit.iter().any(|&t|t!=u) {
            self.hurt(u,u,(self.mon(u).max_hp/10).max(1),I_LIFE_ORB,false);
        }
        Ok(())
    }
}
