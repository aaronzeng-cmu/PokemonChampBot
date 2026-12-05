//! Independent restricted Champions doubles engine. No Showdown runtime calls.
//! The admitted prototype is restricted to six fixed sets/two moves.
use std::ptr;
include!("dex.rs");
const NONE: u32 = 99;
const PREVIEW: u32 = 0; const MOVES: u32 = 1; const REPLACE: u32 = 2; const TERMINAL: u32 = 3;
// Events: switch, move, damage, faint, protect, fail, block, turn, upkeep, win, notarget.
type Event = [i32; 7];
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Core {
    seed: u32, turn: u32, revision: u32, phase: u32, winner: u32, mode: u32,
    // species, HP, maximum HP, speed, attack PP, Protect PP, stall counter, stall turn, brought
    mons: [[u32; 9]; 12], active: [u32; 4], order: [u32; 12],
    seen_map: [u32; 12], seen_count: [u32; 2],
    // Public entries, ordered by first appearance: species, percentage, fainted, moves.
    public: [[i32; 5]; 12], protect: [u32;12], boundaries: u32, completed_turns: u32, decisions: u32,
}
#[derive(Clone)]
struct Env { core: Core, events: [Vec<Event>; 2] }
pub struct Pool { envs: Vec<Env> }
pub struct Snapshot { env: Env }
fn blank() -> Env {
    Env {core: Core {seed:0, turn:0, revision:0, phase:PREVIEW, winner:NONE, mode:0,
        mons:[[0;9];12],active:[NONE;4],order:[0;12],seen_map:[NONE;12],seen_count:[0;2],
        public:[[-1;5];12],protect:[0;12],boundaries:0,completed_turns:0,decisions:0},events:[Vec::new(),Vec::new()]}
}
pub fn chance(seed:u32, turn:u32, uid:u32, tag:u32) -> u32 {
    let mut x=seed ^ turn.wrapping_mul(0x9e3779b9) ^ uid.wrapping_mul(0x85ebca6b) ^ tag.wrapping_mul(0xc2b2ae35);
    x ^= x>>16; x=x.wrapping_mul(0x7feb352d); x^=x>>15; x=x.wrapping_mul(0x846ca68b); x^(x>>16)
}
impl Env {
    fn reference(&self, observer:usize, uid:usize) -> i32 {
        if uid/6==observer {(uid%6) as i32} else {self.core.seen_map[uid] as i32}
    }
    fn emit(&mut self, kind:i32, uid:Option<usize>, target:Option<usize>, a:i32, b:i32) {
        for observer in 0..2 {
            let (side,actor)=uid.map(|u|((u/6!=observer) as i32,self.reference(observer,u))).unwrap_or((-1,-1));
            let (ts,tr)=target.map(|u|((u/6!=observer) as i32,self.reference(observer,u))).unwrap_or((-1,-1));
            self.events[observer].push([kind,side,actor,ts,tr,a,b]);
        }
    }
    fn switch(&mut self, side:usize, slot:usize, id:usize) {
        let uid=side*6+id; let outgoing=self.core.active[side*2+slot];
        if outgoing!=NONE {let u=side*6+outgoing as usize;self.core.mons[u][6]=0;self.core.mons[u][7]=0;self.core.protect[u]=0;}
        let position=self.core.order[side*6..side*6+4].iter().position(|&r|r==id as u32).unwrap();
        self.core.order.swap(side*6+slot,side*6+position);
        self.core.active[side*2+slot]=id as u32;
        if self.core.seen_map[uid]==NONE {self.core.seen_map[uid]=self.core.seen_count[side];self.core.seen_count[side]+=1;}
        self.public_hp(uid); self.emit(1,Some(uid),None,slot as i32,self.core.mons[uid][0] as i32);self.health_event(12,uid);
    }
    fn health_event(&mut self,kind:i32,uid:usize) {
        for observer in 0..2 {
            let m=self.core.mons[uid];let own=uid/6==observer;
            let value=if own {m[1]}else{self.core.public[uid/6*6+self.core.seen_map[uid] as usize][1] as u32};
            let denominator=if m[1]==0 {0} else if own {m[2]} else {100};
            self.events[observer].push([kind,(!own) as i32,self.reference(observer,uid),-1,-1,value as i32,denominator as i32]);
        }
    }
    fn public_hp(&mut self, uid:usize) {
        let m=self.core.mons[uid]; let seen=self.core.seen_map[uid];if seen==NONE{return;}
        let index=uid/6*6+seen as usize;
        let pct=if m[1]==0 {0} else if m[1]==m[2] {100} else {(m[1]*100/m[2]).max(1)};
        let exact=m[1]==0||m[1]==m[2]||([20,50].contains(&pct)&&m[1]*100==m[2]*pct);
        self.core.public[index][0]=m[0] as i32;self.core.public[index][1]=pct as i32;
        self.core.public[index][2]=if exact {pct as i32} else {(pct+1) as i32};
        self.core.public[index][3]=(m[1]==0) as i32;self.core.public[index][4]=self.core.public[index][4].max(0);
    }
    fn bench(&self, side:usize) -> Vec<usize> {
        self.core.order[side*6..side*6+4].iter().map(|&x|x as usize)
            .filter(|&id|self.core.mons[side*6+id][1]>0 && !self.core.active[side*2..side*2+2].contains(&(id as u32))).collect()
    }
    fn forced(&self, side:usize, slot:usize) -> bool {
        let id=self.core.active[side*2+slot]; id!=NONE && self.core.mons[side*6+id as usize][1]==0
    }
    fn options(&self, side:usize, slot:usize) -> Vec<u32> {
        if self.core.phase==TERMINAL || self.core.phase==PREVIEW {return vec![];}
        let bench=self.bench(side); let id=self.core.active[side*2+slot];
        let forced=self.core.phase==REPLACE && self.forced(side,slot);
        if self.core.phase==REPLACE {
            if !forced {return vec![0];}
            let count=(0..2).filter(|&s|self.forced(side,s)).count();
            let mut codes=Vec::new();if count>bench.len(){codes.push(0);}
            codes.extend(bench.iter().map(|&i|i as u32+1));return codes;
        }
        if id==NONE || self.core.mons[side*6+id as usize][1]==0 {return vec![0];}
        let m=self.core.mons[side*6+id as usize]; let mut codes:Vec<u32>=bench.iter().map(|&i|i as u32+1).collect();
        if m[4]>0 {for target in [-2i32,-1,1,2] {if target!=-(slot as i32)-1 {codes.push((9+target) as u32);}}}
        if m[5]>0 {codes.push(14);}
        codes
    }
    fn pairs(&self, side:usize) -> Vec<[u32;2]> {
        let mut pairs=Vec::new();let bench=self.bench(side);
        let needed=(0..2).filter(|&s|self.forced(side,s)).count().min(bench.len());
        for a in self.options(side,0) {for b in self.options(side,1) {
            if (1..7).contains(&a) && a==b {continue;}
            if self.core.phase==REPLACE && [a,b].iter().filter(|&&c|(1..7).contains(&c)).count()!=needed {continue;}
            pairs.push([a,b]);
        }} pairs
    }
    fn needs_action(&self, side:usize) -> bool {
        self.core.phase==PREVIEW || self.core.phase==MOVES || (self.core.phase==REPLACE && !self.bench(side).is_empty() && (0..2).any(|s|self.forced(side,s)))
    }
    fn next_turn(&mut self) {
        self.core.turn+=1;self.core.phase=MOVES;self.core.protect=[0;12];
        self.emit(8,None,None,self.core.turn as i32,0);
    }
    fn unsupported(&self) -> bool {
        self.core.phase==MOVES && (0..4).any(|slot| {
            let id=self.core.active[slot];if id==NONE{return false;}
            let m=self.core.mons[slot/2*6+id as usize];m[1]>0 && m[4]==0 && m[5]==0
        })
    }
    fn step(&mut self, choices:&[[u32;5];2]) -> Result<(),u32> {
        if self.core.phase==TERMINAL{return Err(4);}
        for side in 0..2 {
            if self.needs_action(side) {
                if choices[side][0]!=self.core.revision {return Err(6);}
                if self.core.phase==PREVIEW {
                    let order=&choices[side][1..5];if order.iter().any(|&i|i>=6) || (0..4).any(|i|order[..i].contains(&order[i])) {return Err(2);}
                } else if !self.pairs(side).contains(&[choices[side][1],choices[side][2]]) {return Err(2);}
            } else if choices[side][0]!=u32::MAX {return Err(2);}
        }
        let required=(0..2).filter(|&s|self.needs_action(s)).count() as u32;
        let oldturn=self.core.turn;
        if self.core.phase==PREVIEW {
            for side in 0..2 {
                for i in 0..4 {let id=choices[side][i+1] as usize;self.core.order[side*6+i]=id as u32;self.core.mons[side*6+id][8]=1;}
                let rest:Vec<u32>=(0..6u32).filter(|x|!choices[side][1..5].contains(x)).collect();
                self.core.order[side*6+4..side*6+6].copy_from_slice(&rest);
                for slot in 0..2 {self.switch(side,slot,choices[side][slot+1] as usize);}
            }self.next_turn();
        } else {
            // (priority, speed, tie rank, uid, side, slot, code). No callbacks.
            let mut actions=Vec::new();
            for side in 0..2 {if !self.needs_action(side){continue;}
                for slot in 0..2 {let code=choices[side][slot+1];if code==0 {continue;}
                    let id=self.core.active[side*2+slot] as usize;let uid=side*6+id;
                    let priority=if code<7 {7} else if code==14 {4} else {0};
                    actions.push((priority,self.core.mons[uid][3],chance(self.core.seed,self.core.turn,uid as u32,1),uid,side,slot,code));
                }
            }
            actions.sort_by(|a,b|b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
            let replacing=self.core.phase==REPLACE;let mut protected=[false;12];
            for (index,&(_,_,_,uid,side,slot,code)) in actions.iter().enumerate() {
                if code<7 {self.switch(side,slot,(code-1) as usize);continue;}
                if self.core.mons[uid][1]==0 {continue;}
                if code==14 {
                    self.core.mons[uid][5]-=1;self.core.public[side*6+self.core.seen_map[uid] as usize][4]|=2;
                    let old=self.core.mons[uid][6];let chain=self.core.mons[uid][7]==self.core.turn;
                    let success=index+1<actions.len() && (!chain || old==0 || ((chance(self.core.seed,self.core.turn,uid as u32,2) as u64*old as u64)>>32)==0);
                    self.emit(2,Some(uid),if success {Some(uid)} else {None},1,0);
                    if success {protected[uid]=true;self.core.protect[uid]=1;self.core.mons[uid][6]=if chain && old>0 {(old*3).min(729)} else {3};self.core.mons[uid][7]=self.core.turn+1;self.emit(5,Some(uid),None,0,0);}
                    else {self.core.mons[uid][6]=0;self.core.mons[uid][7]=0;self.emit(6,Some(uid),None,0,0);}
                } else {
                    self.core.mons[uid][4]-=1;self.core.public[side*6+self.core.seen_map[uid] as usize][4]|=1;
                    let loc=code as i32-9;let ts=if loc<0 {side} else {1-side};let tslot=loc.unsigned_abs() as usize-1;
                    let mut target=self.core.active[ts*2+tslot];
                    if ts!=side && (target==NONE || self.core.mons[ts*6+target as usize][1]==0) {
                        let alive:Vec<u32>=self.core.active[ts*2..ts*2+2].iter().copied().filter(|&id|id!=NONE && self.core.mons[ts*6+id as usize][1]>0).collect();
                        // With no living foe, the reference uses foe slot 0
                        // for the public failed-move identity.
                        target=if alive.is_empty(){self.core.active[ts*2]}else{alive[((chance(self.core.seed,self.core.turn,uid as u32,3) as u64*alive.len() as u64)>>32) as usize]};
                    }
                    let tu=if target==NONE {None} else {Some(ts*6+target as usize)};
                    self.emit(2,Some(uid),tu,0,0);
                    if tu.is_none() || self.core.mons[tu.unwrap()][1]==0 {self.emit(if tu.is_some(){6}else{11},Some(uid),None,0,0);continue;}
                    let tu=tu.unwrap();if protected[tu] {self.emit(7,Some(tu),None,0,0);continue;}
                    self.core.mons[tu][1]=self.core.mons[tu][1].saturating_sub(50);self.public_hp(tu);self.health_event(3,tu);
                    if self.core.mons[tu][1]==0 {self.core.mons[tu][6]=0;self.core.mons[tu][7]=0;self.core.protect[tu]=0;self.emit(4,Some(tu),None,0,0);}
                    let alive=[0,1].map(|s|self.core.order[s*6..s*6+4].iter().any(|&r|self.core.mons[s*6+r as usize][1]>0));
                    if !alive[0] || !alive[1] {self.core.phase=TERMINAL;self.core.winner=if !alive[0]{1}else{0};self.emit(10,None,None,self.core.winner as i32,0);break;}
                }
            }
            if self.core.phase!=TERMINAL {
                if !replacing {self.core.protect=[0;12];self.emit(9,None,None,0,0);for m in &mut self.core.mons {if m[7]!=self.core.turn+1 {m[6]=0;m[7]=0;}}}
                let needs=(0..2).any(|s|!self.bench(s).is_empty()&&(0..2).any(|slot|self.forced(s,slot)));
                if needs {self.core.phase=REPLACE;} else {self.next_turn();}
            }
        }
        self.core.revision+=1;self.core.boundaries+=1;self.core.decisions+=required;
        if oldturn>=1 && (self.core.turn>oldturn || self.core.phase==TERMINAL) {self.core.completed_turns+=1;}
        Ok(())
    }
}
#[no_mangle] pub extern "C" fn pcb_abi() -> u32 {1}
#[no_mangle] pub extern "C" fn pcb_core_size() -> usize {std::mem::size_of::<Core>()}
#[no_mangle] pub extern "C" fn pcb_chance(seed:u32,turn:u32,uid:u32,tag:u32)->u32 {chance(seed,turn,uid,tag)}
#[no_mangle] pub extern "C" fn pcb_new(n:usize)->*mut Pool {if n==0||n>4096{return ptr::null_mut();}Box::into_raw(Box::new(Pool {envs:(0..n).map(|_|blank()).collect()}))}
#[no_mangle] pub unsafe extern "C" fn pcb_free(pool:*mut Pool) {if !pool.is_null(){drop(Box::from_raw(pool));}}
#[no_mangle] pub unsafe extern "C" fn pcb_reset(pool:*mut Pool,index:usize,species:*const u32,seed:u32,mode:u32)->u32 {
    if pool.is_null()||species.is_null(){return 1;}let pool=&mut *pool;if index>=pool.envs.len()||mode>1{return 1;}
    let input=std::slice::from_raw_parts(species,12);for side in 0..2 {let p=&input[side*6..side*6+6];if p.iter().any(|&i|i>=6)||(0..6).any(|i|p[..i].contains(&p[i])){return 3;}}
    let mut env=blank();env.core.seed=seed;env.core.mode=mode;
    for i in 0..12 {let sp=input[i] as usize;let hp=BASE[sp][0]+75;env.core.mons[i]=[sp as u32,hp,hp,BASE[sp][5]+20,PP[0],PP[1],0,0,0];env.core.order[i]=(i%6) as u32;}
    pool.envs[index]=env;0
}
#[no_mangle] pub unsafe extern "C" fn pcb_step_batch(pool:*mut Pool,indices:*const u32,choices:*const u32,n:usize,errors:*mut u32)->u32 {
    if pool.is_null()||indices.is_null()||choices.is_null()||errors.is_null()||n>4096{return 1;}let pool=&mut *pool;
    let ids=std::slice::from_raw_parts(indices,n);let choices=std::slice::from_raw_parts(choices,n*10);let errors=std::slice::from_raw_parts_mut(errors,n);
    for i in 0..n {let index=ids[i] as usize;if index>=pool.envs.len(){errors[i]=1;continue;}
        let c:[u32;10]=choices[i*10..i*10+10].try_into().unwrap();let c=[c[..5].try_into().unwrap(),c[5..].try_into().unwrap()];
        let env=&mut pool.envs[index];let before=env.core;let lengths=[env.events[0].len(),env.events[1].len()];
        errors[i]=match env.step(&c){Ok(())=>if env.unsupported(){
            env.core=before;for side in 0..2 {env.events[side].truncate(lengths[side]);}3
        }else{0},Err(code)=>code};
    }0
}
#[no_mangle] pub unsafe extern "C" fn pcb_core(pool:*const Pool,index:usize,out:*mut Core)->u32 {if pool.is_null()||out.is_null(){return 1;}let p=&*pool;if index>=p.envs.len(){return 1;}ptr::write(out,p.envs[index].core);0}
#[no_mangle] pub unsafe extern "C" fn pcb_pairs(pool:*const Pool,index:usize,side:usize,out:*mut u32)->i32 {
    if pool.is_null()||out.is_null()||side>1{return -1;}let p=&*pool;if index>=p.envs.len(){return -1;}let e=&p.envs[index];if !e.needs_action(side)||e.core.phase==PREVIEW{return 0;}
    let pairs=e.pairs(side);if pairs.len()>128{return -1;}for (i,pair) in pairs.iter().enumerate(){ptr::copy_nonoverlapping(pair.as_ptr(),out.add(i*2),2);}pairs.len() as i32
}
#[no_mangle] pub unsafe extern "C" fn pcb_events(pool:*const Pool,index:usize,side:usize,out:*mut Event,capacity:usize)->usize {
    if pool.is_null()||side>1{return usize::MAX;}let p=&*pool;if index>=p.envs.len(){return usize::MAX;}let events=&p.envs[index].events[side];
    if !out.is_null()&&capacity>=events.len(){ptr::copy_nonoverlapping(events.as_ptr(),out,events.len());}events.len()
}
#[no_mangle] pub unsafe extern "C" fn pcb_snapshot(pool:*const Pool,index:usize)->*mut Snapshot {if pool.is_null(){return ptr::null_mut();}let p=&*pool;if index>=p.envs.len(){return ptr::null_mut();}Box::into_raw(Box::new(Snapshot {env:p.envs[index].clone()}))}
#[no_mangle] pub unsafe extern "C" fn pcb_restore(pool:*mut Pool,index:usize,snapshot:*const Snapshot)->u32 {if pool.is_null()||snapshot.is_null(){return 1;}let p=&mut *pool;if index>=p.envs.len(){return 1;}p.envs[index]=(*snapshot).env.clone();0}
#[no_mangle] pub unsafe extern "C" fn pcb_snapshot_free(snapshot:*mut Snapshot){if !snapshot.is_null(){drop(Box::from_raw(snapshot));}}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn unsupported_struggle_exit_is_atomic() {unsafe {
        let p=pcb_new(1);let species=[0,1,2,3,4,5,0,1,2,3,4,5];assert_eq!(pcb_reset(p,0,species.as_ptr(),37,0),0);
        let preview=[[0,0,1,2,3],[0,0,1,2,3]];assert!( (&mut *p).envs[0].step(&preview).is_ok());
        for uid in 0..2 {(&mut *p).envs[0].core.mons[uid][4]=1;(&mut *p).envs[0].core.mons[uid][5]=0;}
        let old=(&mut *p).envs[0].clone();let ids=[0];let c=[1,10,10,0,0,1,14,14,0,0];let mut errors=[0];
        assert_eq!(pcb_step_batch(p,ids.as_ptr(),c.as_ptr(),1,errors.as_mut_ptr()),0);assert_eq!(errors[0],3);
        let bytes=|c:&Core|std::slice::from_raw_parts(c as *const Core as *const u8,std::mem::size_of::<Core>()).to_vec();
        assert_eq!(bytes(&old.core),bytes(&(&mut *p).envs[0].core));assert_eq!(old.events,(&mut *p).envs[0].events);pcb_free(p);
    }}
    #[test] fn clone_copies_history_and_named_chance() {unsafe {
        let p=pcb_new(1);let species=[0,1,2,3,4,5,0,1,2,3,4,5];pcb_reset(p,0,species.as_ptr(),37,0);
        (&mut *p).envs[0].step(&[[0,0,1,2,3],[0,0,1,2,3]]).unwrap();let snapshot=pcb_snapshot(p,0);
        (&mut *p).envs[0].step(&[[1,10,10,0,0],[1,11,11,0,0]]).unwrap();let after=(&mut *p).envs[0].clone();
        pcb_restore(p,0,snapshot);(&mut *p).envs[0].step(&[[1,10,10,0,0],[1,11,11,0,0]]).unwrap();
        assert_eq!(after.events,(&mut *p).envs[0].events);assert_eq!(after.core.mons,(&mut *p).envs[0].core.mons);
        pcb_snapshot_free(snapshot);pcb_free(p);
    }}
}
