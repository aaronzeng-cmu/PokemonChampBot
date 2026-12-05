// Closed native lifecycle for the frozen implementation cohort. Not admitted.
include!("battle_core.rs");
include!("battle_dex.rs");

#[repr(C)] #[derive(Clone,Copy,Debug,Default,PartialEq)]
pub struct BattleChoice {kind:u32, slot:u32, target:i32, mega:u32}
#[repr(C)] #[derive(Clone,Copy,Debug,Default,PartialEq)]
pub struct Pending {kind:u32, slot:u32, uid:u32, choice:BattleChoice, speed:i32, priority:i32}
#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)]
pub struct BattleState {
    core:DispatchState, pending:[Pending;12], pending_count:u32,
    force_switch:[u32;4], queue_draws:u32, residual_draws:u32,
    winner:i32, residual_done:u32, reward_delivered:u32,
}
#[derive(Clone,Debug,PartialEq)]
struct NativeBattle {core:Dispatch, queue:Vec<Pending>, force:[u32;4],
    queue_draws:u32,residual_draws:u32,winner:i32,residual_done:bool,reward_delivered:bool}
pub struct BattlePool {envs:Vec<Option<NativeBattle>>}
pub struct BattleSnapshot {env:NativeBattle}

// Choices: 0 pass, 1 move (slot 4 = Struggle), 2 switch to source roster slot.
// Queue kinds/order: 1 move/200, 2 switch/103, 3 Mega/104,
// 4 runSwitch/101, 5 residual/300, 6 replacement/3.
impl NativeBattle {
    fn state(&self)->BattleState {
        let mut pending=[Pending::default();12];pending[..self.queue.len()].copy_from_slice(&self.queue);
        BattleState{core:self.core.state,pending,pending_count:self.queue.len() as u32,
            force_switch:self.force,queue_draws:self.queue_draws,residual_draws:self.residual_draws,
            winner:self.winner,residual_done:self.residual_done as u32,reward_delivered:self.reward_delivered as u32}
    }
    fn order(a:&Pending)->u32 {match a.kind {1=>200,2=>103,3=>104,4=>101,5=>300,6=>3,_=>0}}
    fn key(a:&Pending)->(u32,i32,i32){(Self::order(a),-a.priority,-a.speed)}
    fn named(&mut self,channel:u32,n:u32)->u32 {
        let counter=if channel==8 {&mut self.queue_draws}else{&mut self.residual_draws};
        let word=pm_chance(self.core.state.seed,self.core.state.roster.turn,0,0,channel,*counter);
        *counter+=1;uniform(word,n)
    }
    fn sorted(&mut self,mut xs:Vec<Pending>)->Vec<Pending> {
        // Pinned selection sort followed by forward Fisher-Yates per tie group.
        let mut start=0;
        while start<xs.len() {
            let mut best=start;for i in start+1..xs.len(){if Self::key(&xs[i])<Self::key(&xs[best]){best=i;}}
            xs.swap(start,best);let key=Self::key(&xs[start]);let mut end=start+1;
            for i in start+1..xs.len(){if Self::key(&xs[i])==key{xs.swap(end,i);end+=1;}}
            for i in start..end.saturating_sub(1){let j=i+self.named(8,(end-i) as u32) as usize;xs.swap(i,j);}
            start=end;
        }xs
    }
    fn move_id(&self,a:&Pending)->u32 {if a.choice.slot==4 {M_STRUGGLE}else{self.core.mon(a.uid as usize).moves[a.choice.slot as usize]}}
    fn target_refresh(&mut self,a:&mut Pending,initial:bool)->Result<(),u32>{
        let u=a.uid as usize;a.speed=if a.kind==5 {1}else{self.core.speed(u)};
        if a.kind!=1{return Ok(());}
        let m=self.move_id(a);let kind=dispatch_move(m).ok_or(3u32)?.target;
        if initial&&a.choice.target==0 {
            let mut input=self.target_input(a,kind);input.target_loc=0;
            let ts=targets(&input)?;
            let foes:Vec<_>=(0..4).filter(|&s|s/2!=a.slot as usize/2&&input.alive[s]!=0).collect();
            let t=if kind==5 {a.slot as usize}else if !foes.is_empty(){foes[uniform(self.core.word(0),foes.len() as u32) as usize]}else{(1-a.slot as usize/2)*2};
            self.core.state.draw_counter+=ts.draws_used;
            a.choice.target=if t/2==a.slot as usize/2 {-((t%2+1) as i32)}else{(t%2+1) as i32};
        }
        let ts=targets(&self.target_input(a,kind))?;self.core.state.draw_counter+=ts.draws_used;
        a.priority=self.core.priority(u,m);Ok(())
    }
    fn target_input(&self,a:&Pending,kind:u32)->TargetInput {
        let mut alive=std::array::from_fn(|s|{let u=self.core.state.roster.active[s];(u>=0&&self.core.mon(u as usize).hp>0) as u32});
        alive[a.slot as usize]=1;
        TargetInput{source:a.slot,kind,target_loc:a.choice.target,alive,draw:self.core.word(0),
            tracks_target:0,original_target:-1,redirects:[-1;4]}
    }
    fn refresh(&mut self)->Result<(),u32>{
        let old=std::mem::take(&mut self.queue);let mut xs=Vec::new();
        for mut a in old {self.target_refresh(&mut a,false)?;xs.push(a);}
        self.queue=self.sorted(xs);Ok(())
    }
    fn bench(&self,side:usize)->Vec<usize>{
        self.core.state.roster.brought[side*6..side*6+4].iter().filter_map(|&u|
            if u>=0&&self.core.mon(u as usize).hp>0&&!self.core.state.roster.active.contains(&u){Some(u as usize)}else{None}).collect()
    }
    fn terminal(&mut self)->bool {
        let alive:Vec<_>=(0..2).map(|s|self.core.state.roster.brought[s*6..s*6+4].iter()
            .any(|&u|u>=0&&self.core.mon(u as usize).hp>0)).collect();
        if alive.iter().all(|&b|b){return false;}
        self.winner=if alive[0]{0}else if alive[1]{1}else{
            self.core.history.iter().rev().find(|e|e.kind==13).map(|e|e.target/6).unwrap_or(2)};
        self.core.state.roster.phase=4;true
    }
    fn clear_out(&mut self,u:usize){
        let p=&mut self.core.state.roster.mons[u];p.stages=[0;7];p.protect=0;p.stall_counter=0;p.stall_turn=0;
        p.last_move=0;p.damage_this_turn=0;p.ability_started=0;p.item_started=0;
        if p.hp==0 {p.status=0;}
        self.core.state.flinch[u]=0;
    }
    fn entry(&mut self,us:&[usize]) {
        let mut xs=us.to_vec();xs.sort_by_key(|&u|-self.core.speed(u));
        for u in xs {
            self.core.state.roster.mons[u].ability_started=1;self.core.state.roster.mons[u].item_started=1;
            match self.core.mon(u).ability {
                A_GRASSY_SURGE=>if self.core.state.roster.terrain==0 {
                    self.core.state.roster.terrain=1;self.core.state.roster.terrain_turns=5;
                    self.core.state.terrain_source=u as i32;self.core.event(12,u,u,5,1);
                },
                A_INTIMIDATE=>for t in self.core.living() {if t/6!=u/6 {let mut c=[0;7];c[0]=-1;self.core.boost(u,t,c,A_INTIMIDATE);}},
                _=>{},
            }
        }self.core.update();
    }
    fn insert(&mut self,a:Pending){
        let key=Self::key(&a);let first=self.queue.iter().position(|x|key<=Self::key(x));
        if let Some(first)=first {
            let last=self.queue.iter().position(|x|key<Self::key(x)).unwrap_or(self.queue.len());
            let at=if first==last{first}else{first+self.core.draw((last-first+1) as u32) as usize};
            self.queue.insert(at,a);
        }else{self.queue.push(a);}
    }
    fn switch(&mut self,a:Pending){
        let slot=a.slot as usize;let u=self.core.state.roster.active[slot] as usize;
        let target=slot/2*6+a.choice.slot as usize;
        self.clear_out(u);self.queue.retain(|x|x.kind==5||x.uid as usize!=u);
        self.core.state.roster.active[slot]=target as i32;
        // Preserve Showdown's brought roster swaps; the two omitted sets stay private.
        let start=slot/2*6;let oldpos=self.core.state.roster.brought[start..start+4].iter().position(|&x|x==target as i32).unwrap()+start;
        self.core.state.roster.brought.swap(start+slot%2,oldpos);
        let p=&mut self.core.state.roster.mons[target];p.active_turns=0;
        self.core.state.active_move_actions[target]=0;
        self.force[slot]=0;self.core.event(19,u,target,slot as i32,0);
        self.insert(Pending{kind:4,slot:a.slot,uid:target as u32,speed:self.core.speed(target),..Default::default()});
    }
    fn mega(&mut self,u:usize)->Result<(),u32>{
        let p=self.core.mon(u);let (species,ability)=mega_form(p.species,p.item).ok_or(2u32)?;
        let mut s=SetInput{species,item:p.item,ability,nature:p.nature,gender:p.gender,level:p.level,
            points:p.points,ivs:p.ivs,moves:p.moves};
        let transformed=initialize(&s);s.species=species;
        let q=&mut self.core.state.roster.mons[u];q.species=species;q.base_species=species;
        q.ability=ability;q.base_ability=ability;q.stats=transformed.stats;q.types=transformed.types;q.mega_evolved=1;
        self.core.state.roster.mega_used[u/6]=1;self.core.event(20,u,u,species as i32,ability);Ok(())
    }
    fn residual(&mut self){
        // Callback list collected before execution. Fainted holders participate
        // in sorting but their callbacks are skipped, as in fieldEvent.
        let mut hs:Vec<(u32,i32,u32,usize,u32)>=Vec::new();
        for slot in 0..4 {let u=self.core.state.roster.active[slot] as usize;let p=self.core.mon(u);let speed=-self.core.speed(u);
            if self.core.state.roster.terrain!=0 {hs.push((5,speed,2,u,1));}
            if p.item==I_LEFTOVERS {hs.push((5,speed,4,u,2));}
            if p.status==1 {hs.push((10,speed,2,u,3));}
            if p.protect!=0 {hs.push((u32::MAX,speed,2,u,4));}
            if p.stall_turn>0 {hs.push((u32::MAX,speed,2,u,5));}
            if self.core.state.flinch[u]!=0 {hs.push((u32::MAX,speed,2,u,6));}
        }
        if self.core.state.roster.terrain!=0 {hs.insert(0,(27,-1,7,0,7));}
        let key=|x:&(u32,i32,u32,usize,u32)|(x.0,x.1,x.2);
        let mut start=0;while start<hs.len(){
            let mut best=start;for i in start+1..hs.len(){if key(&hs[i])<key(&hs[best]){best=i;}}
            hs.swap(start,best);let k=key(&hs[start]);let mut end=start+1;
            for i in start+1..hs.len(){if key(&hs[i])==k{hs.swap(end,i);end+=1;}}
            for i in start..end.saturating_sub(1){let j=i+self.named(9,(end-i) as u32) as usize;hs.swap(i,j);}start=end;
        }
        for (_,_,_,u,kind) in hs {
            if kind!=7&&self.core.mon(u).hp==0 {continue;}
            match kind {
                1=>if self.core.grounded(u){self.core.heal(u,self.core.mon(u).max_hp/16,1);},
                2=>self.core.heal(u,self.core.mon(u).max_hp/16,I_LEFTOVERS),
                3=>{self.core.hurt(u,u,(self.core.mon(u).max_hp/16).max(1),1,false);},
                4=>self.core.state.roster.mons[u].protect=0,
                5=>{self.core.state.roster.mons[u].stall_turn-=1;if self.core.mon(u).stall_turn==0 {self.core.state.roster.mons[u].stall_counter=0;}},
                6=>self.core.state.flinch[u]=0,
                7=>{self.core.state.roster.terrain_turns-=1;if self.core.state.roster.terrain_turns==0 {self.core.state.roster.terrain=0;self.core.state.terrain_source=-1;}},
                _=>{},
            }if self.terminal(){return;}
        }self.core.update();self.residual_done=true;
    }
    fn advance(&mut self)->Result<(),u32>{
        while !self.queue.is_empty(){
            let a=self.queue.remove(0);let u=a.uid as usize;
            match a.kind {
                1=>{
                    if self.core.state.roster.active[a.slot as usize]!=u as i32||self.core.mon(u).hp==0 {continue;}
                    let start=self.core.history.len();let will=self.queue.iter().any(|x|[1,2,6].contains(&x.kind));
                    self.core.move_action(a.slot as usize,TurnChoice{slot:a.choice.slot,target:a.choice.target,flags:0},will)?;
                    if self.core.history[start..].iter().any(|e|e.kind==18)&&!self.bench(u/6).is_empty(){self.force[a.slot as usize]=1;}
                },
                2|6=>self.switch(a),
                3=>self.mega(u)?,
                4=>{
                    let mut entrants=vec![u];while self.queue.first().map(|x|x.kind==4).unwrap_or(false){entrants.push(self.queue.remove(0).uid as usize);}
                    self.entry(&entrants);
                },
                5=>self.residual(),_=>return Err(3),
            }
            self.core.faint_cleanup();
            for u in 0..12 {if self.core.mon(u).hp==0 {self.core.state.roster.mons[u].last_move=0;}}
            if self.terminal(){return Ok(());}
            if self.queue.is_empty() {for slot in 0..4{let u=self.core.state.roster.active[slot] as usize;
                if self.core.mon(u).hp==0 {self.core.state.roster.mons[u].status=7;
                    if !self.bench(slot/2).is_empty(){self.force[slot]=1;}}}}
            self.core.update();
            if self.force.iter().any(|&x|x!=0) {self.core.state.roster.phase=if self.residual_done {2}else{3};return Ok(());}
            if self.queue.first().map(|a|a.kind==1).unwrap_or(false){self.refresh()?;}
        }
        self.core.state.roster.turn+=1;self.core.state.finished_turns+=1;
        for u in self.core.living(){self.core.state.roster.mons[u].active_turns+=1;}
        self.core.state.roster.phase=1;Ok(())
    }
    fn validate(&self,cs:&[BattleChoice;4])->Result<(),u32>{
        let phase=self.core.state.roster.phase;if phase==4{return Err(4);}
        for side in 0..2 {let mut switches=Vec::new();let mut megas=0;
            // With one reserve and two empty positions, either slot may be filled.
            let required=(side*2..side*2+2).filter(|&s|self.force[s]!=0).count().min(self.bench(side).len());
            let mut filled=0;
            for slot in side*2..side*2+2 {let c=cs[slot];let u=self.core.state.roster.active[slot] as usize;let p=self.core.mon(u);
                if c.kind==2 {
                    if c.mega!=0||c.target!=0||c.slot>=6||((phase==2||phase==3)&&self.force[slot]==0){return Err(2);}
                    let target=side*6+c.slot as usize;if !self.bench(side).contains(&target)||switches.contains(&target){return Err(2);}
                    switches.push(target);filled+=1;continue;
                }
                if phase!=1||p.hp==0 {
                    if c!=BattleChoice::default(){return Err(2);}continue;
                }
                if c.kind!=1||c.slot>4||c.mega>1||!(-2..=2).contains(&c.target){return Err(2);}
                let available:Vec<_>=(0..4).filter(|&i|p.pp[i]>0&&!(p.moves[i]==M_FAKE_OUT&&self.core.state.active_move_actions[u]>0)).collect();
                if c.slot==4 {if !available.is_empty()||c.target!=0||c.mega!=0{return Err(2);}}
                else if !available.contains(&(c.slot as usize)){return Err(2);}
                let m=if c.slot==4 {M_STRUGGLE}else{p.moves[c.slot as usize]};let kind=dispatch_move(m).ok_or(3u32)?.target;
                if [0,2].contains(&kind) {
                    if c.target==0||c.target== -((slot%2+1) as i32){return Err(2);}
                    let t=if c.target>0{(1-side)*2+c.target as usize-1}else{side*2+(-c.target) as usize-1};
                    let _=t; // Geometric menus include fainted targets; resolution retargets.
                }else if c.target!=0{return Err(2);}
                if c.mega!=0 {if self.core.state.roster.mega_used[side]!=0||mega_form(p.species,p.item).is_none(){return Err(2);}megas+=1;}
            }
            if megas>1||((phase==2||phase==3)&&filled!=required){return Err(2);}
        }Ok(())
    }
    fn step(&mut self,cs:[BattleChoice;4],revision:u32)->Result<(),u32>{
        if revision!=self.core.state.roster.revision{return Err(6);}self.validate(&cs)?;
        let ordinary=self.core.state.roster.phase==1;
        if ordinary {
            self.core.state.draw_counter=0;self.queue_draws=0;self.residual_draws=0;self.residual_done=false;
            self.core.state.action_order=[-1;4];self.core.state.action_count=0;
            for u in self.core.living(){self.core.state.roster.mons[u].damage_this_turn=0;}
        }
        let old=std::mem::take(&mut self.queue);let mut new=Vec::new();
        for slot in 0..4 {let c=cs[slot];if c.kind==0{continue;}let u=self.core.state.roster.active[slot] as u32;
            if c.mega!=0 {new.push(Pending{kind:3,slot:slot as u32,uid:u,speed:self.core.speed(u as usize),..Default::default()});}
            let mut a=Pending{kind:if c.kind==2 {if ordinary{2}else{6}}else{1},slot:slot as u32,uid:u,choice:c,..Default::default()};
            self.target_refresh(&mut a,true)?;new.push(a);
        }
        self.queue=self.sorted(new);self.queue.extend(old);self.force=[0;4];
        if ordinary {
            self.queue.push(Pending{kind:5,..Default::default()});
            self.core.update();
            if self.queue.first().map(|a|a.kind==1).unwrap_or(false){self.refresh()?;}
        }
        self.advance()?;self.core.state.roster.revision+=1;Ok(())
    }
}

#[no_mangle] pub extern "C" fn pb_abi()->u32 {1}
#[no_mangle] pub extern "C" fn pb_size(kind:u32)->usize {match kind{0=>std::mem::size_of::<BattleState>(),1=>std::mem::size_of::<BattleChoice>(),_=>0}}
#[no_mangle] pub extern "C" fn pb_new(width:usize)->*mut BattlePool {if width==0||width>4096{return ptr::null_mut();}Box::into_raw(Box::new(BattlePool{envs:vec![None;width]}))}
#[no_mangle] pub unsafe extern "C" fn pb_free(p:*mut BattlePool){if !p.is_null(){drop(Box::from_raw(p));}}
#[no_mangle] pub unsafe extern "C" fn pb_reset(p:*mut BattlePool,index:usize,sets:*const SetInput,bring:*const u32,seed:u32)->u32 {
    if p.is_null()||sets.is_null()||bring.is_null()||index>=(&*p).envs.len(){return 1;}
    let inputs=std::slice::from_raw_parts(sets,12);let bs=std::slice::from_raw_parts(bring,8);
    for side in 0..2 {
        let team=&inputs[side*6..side*6+6];
        if !DISPATCH_SETS.chunks(6).any(|original|team.iter().all(|s|original.contains(s))&&team.iter().enumerate().all(|(i,s)|!team[..i].contains(s))){return 3;}
        let xs=&bs[side*4..side*4+4];if xs.iter().enumerate().any(|(i,&v)|v>=6||xs[..i].contains(&v)){return 2;}
    }
    let mut roster=RosterState{mons:std::array::from_fn(|i|initialize(&inputs[i])),active:[-1;4],order:std::array::from_fn(|i|(i%6) as u32),brought:[-1;12],turn:1,phase:1,revision:0,mega_used:[0;2],terrain:0,terrain_turns:0,weather:0,weather_turns:0};
    for side in 0..2 {for i in 0..4 {let u=side*6+bs[side*4+i] as usize;roster.brought[side*6+i]=u as i32;if i<2{roster.active[side*2+i]=u as i32;roster.mons[u].active_turns=1;}}}
    let mut env=NativeBattle{core:Dispatch{state:DispatchState{roster,active_move_actions:[0;12],flinch:[0;12],seed,draw_counter:0,terrain_source:-1,finished_turns:0,action_order:[-1;4],action_count:0},history:Vec::new()},queue:Vec::new(),force:[0;4],queue_draws:0,residual_draws:0,winner:-1,residual_done:false,reward_delivered:false};
    env.entry(&env.core.living());(&mut *p).envs[index]=Some(env);0
}
#[no_mangle] pub unsafe extern "C" fn pb_read(p:*const BattlePool,index:usize,out:*mut BattleState)->u32 {
    if p.is_null()||out.is_null()||index>=(&*p).envs.len(){return 1;}match &(&*p).envs[index]{Some(e)=>{ptr::write(out,e.state());0},None=>4}
}
#[no_mangle] pub unsafe extern "C" fn pb_step(p:*mut BattlePool,index:usize,choices:*const BattleChoice,revision:u32)->u32 {
    if p.is_null()||choices.is_null()||index>=(&*p).envs.len(){return 1;}let e=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
    let cs=std::slice::from_raw_parts(choices,4);let mut next=e.clone();match next.step([cs[0],cs[1],cs[2],cs[3]],revision){Ok(())=>{*e=next;0},Err(code)=>code}
}
#[no_mangle] pub unsafe extern "C" fn pb_patch(p:*mut BattlePool,index:usize,patch:*const DiagnosticPatch)->u32 {
    if p.is_null()||patch.is_null()||index>=(&*p).envs.len(){return 1;}
    let e=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};let c=*patch;
    if e.core.state.roster.phase!=1||c.uid>=12{return 2;}
    let old=e.core.mon(c.uid as usize);
    if c.hp==0||c.hp>old.max_hp||![0,1,2,6].contains(&c.status)||
        (if c.status==6{!(1..=3).contains(&c.status_time)}else{c.status_time!=0})||
        c.stages.iter().any(|&v|!(-6..=6).contains(&v))||c.pp.iter().zip(old.max_pp).any(|(&a,b)|a>b)||
        c.active_move_actions>1000||![0,3,9,27,81,243,729].contains(&c.stall_counter)||
        c.stall_duration>2||((c.stall_counter==0)!=(c.stall_duration==0)){return 2;}
    let u=c.uid as usize;let mon=&mut e.core.state.roster.mons[u];
    mon.hp=c.hp;mon.status=c.status;mon.status_turns=c.status_time;mon.stages=c.stages;mon.pp=c.pp;
    mon.stall_counter=c.stall_counter;mon.stall_turn=c.stall_duration;
    e.core.state.active_move_actions[u]=c.active_move_actions;0
}
#[no_mangle] pub unsafe extern "C" fn pb_reward(p:*mut BattlePool,index:usize,out:*mut i32)->u32 {
    if p.is_null()||out.is_null()||index>=(&*p).envs.len(){return 1;}
    let e=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
    let reward=if e.core.state.roster.phase==4&&!e.reward_delivered {e.reward_delivered=true;
        match e.winner {0=>1,1=>-1,_=>0}}else{0};ptr::write(out,reward);ptr::write(out.add(1),-reward);0
}
#[no_mangle] pub unsafe extern "C" fn pb_history_len(p:*const BattlePool,index:usize)->usize {
    if p.is_null()||index>=(&*p).envs.len(){return 0;}(&*p).envs[index].as_ref().map(|e|e.core.history.len()).unwrap_or(0)
}
#[no_mangle] pub unsafe extern "C" fn pb_history(p:*const BattlePool,index:usize,out:*mut DispatchEvent,capacity:usize)->u32 {
    if p.is_null()||out.is_null()||index>=(&*p).envs.len(){return 1;}
    let e=match &(&*p).envs[index]{Some(e)=>e,None=>return 4};
    if capacity<e.core.history.len(){return 2;}ptr::copy_nonoverlapping(e.core.history.as_ptr(),out,e.core.history.len());0
}
#[no_mangle] pub unsafe extern "C" fn pb_snapshot(p:*const BattlePool,index:usize)->*mut BattleSnapshot {
    if p.is_null()||index>=(&*p).envs.len(){return ptr::null_mut();}(&*p).envs[index].as_ref().map(|e|Box::into_raw(Box::new(BattleSnapshot{env:e.clone()}))).unwrap_or(ptr::null_mut())
}
#[no_mangle] pub unsafe extern "C" fn pb_restore(p:*mut BattlePool,index:usize,s:*const BattleSnapshot)->u32 {
    if p.is_null()||s.is_null()||index>=(&*p).envs.len(){return 1;}(&mut *p).envs[index]=Some((*s).env.clone());0
}
#[no_mangle] pub unsafe extern "C" fn pb_snapshot_free(p:*mut BattleSnapshot){if !p.is_null(){drop(Box::from_raw(p));}}

#[cfg(test)] mod lifecycle_tests {
    use super::*;
    #[test] fn rejection_preserves_pending_history_and_chance(){unsafe{
        let p=pb_new(1);let bs=[1,5,0,2,0,1,4,5];assert_eq!(pb_reset(p,0,DISPATCH_SETS.as_ptr(),bs.as_ptr(),42),0);
        let old=(&*p).envs[0].clone();let cs=[BattleChoice{kind:1,slot:99,target:0,mega:0};4];
        assert_eq!(pb_step(p,0,cs.as_ptr(),0),2);assert_eq!((&*p).envs[0],old);pb_free(p);
    }}
    #[test] fn snapshot_owns_interruption_and_history(){unsafe{
        let p=pb_new(2);let bs=[1,5,0,2,0,1,4,5];assert_eq!(pb_reset(p,0,DISPATCH_SETS.as_ptr(),bs.as_ptr(),42),0);
        let e=(&mut *p).envs[0].as_mut().unwrap();e.queue.push(Pending{kind:5,..Default::default()});e.force[0]=1;e.queue_draws=31;
        let old=e.clone();let snap=pb_snapshot(p,0);e.queue.clear();e.force=[0;4];e.core.history.clear();
        assert_eq!(pb_restore(p,1,snap),0);assert_eq!((&*p).envs[1].as_ref().unwrap(),&old);pb_snapshot_free(snap);pb_free(p);
    }}
    #[test] fn four_way_queue_ties_are_permutations(){
        let mut seen=std::collections::BTreeSet::new();unsafe{
            let p=pb_new(1);let bs=[1,5,0,2,0,1,4,5];assert_eq!(pb_reset(p,0,DISPATCH_SETS.as_ptr(),bs.as_ptr(),42),0);
            let e=(&mut *p).envs[0].as_mut().unwrap();
            for seed in 0..1000 {e.core.state.seed=seed;e.queue_draws=0;
                let sorted=e.sorted((0..4).map(|uid|Pending{kind:1,uid,speed:100,..Default::default()}).collect());
                assert_eq!(e.queue_draws,3);seen.insert(sorted.iter().map(|a|a.uid).collect::<Vec<_>>());
            }assert_eq!(seen.len(),24);pb_free(p);
        }
    }
}
