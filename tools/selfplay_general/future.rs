// Trusted comparison extension. Never called by a learner-facing export.
#[derive(Clone,Debug,PartialEq)]
struct FutureDraw {turn:u32,channel:u32,occurrence:u32,word:u32}
impl Dispatch {
    fn record_draw(&mut self,channel:u32,occurrence:u32,word:u32){
        self.chance_trace.push(FutureDraw{turn:self.state.roster.turn,channel,occurrence,word});
    }
    fn consume_gameplay(&mut self,n:u32){for _ in 0..n {
        let occurrence=self.state.draw_counter;let word=self.word(0);
        self.record_draw(7,occurrence,word);self.state.draw_counter+=1;
    }}
}
impl PreviewEnv {
    fn future(&self)->Result<J,u32>{
        let b=self.battle.as_ref().ok_or(4u32)?;let c=&b.core;let r=&c.state.roster;
        if !c.faint_queue.is_empty(){return Err(3);}
        let mons=ja((0..12).map(|u|{
            if !r.brought.contains(&(u as i32)){return J::Null;}
            let p=c.mon(u);let set=self.state.sets[u];
            let volatiles=ja([
                ("flinch",c.state.flinch[u],1,0),
                ("protect",p.protect,1,0),
                ("stall",p.stall_counter,p.stall_turn,p.stall_counter)
            ].into_iter().filter(|(_,present,_,_)|*present!=0).map(|(id,_,duration,counter)|jo([
                ("id",js(id)),("duration",ji(duration)),("counter",ji(counter))
            ])));
            jo([("cached_speed",ji(c.cached_speed[u])),("active",J::Bool(r.active.contains(&(u as i32))&&p.hp>0)),
                ("started",J::Bool(r.active.contains(&(u as i32))&&p.hp>0)),
                ("fainted",J::Bool(c.public_fainted[u])),("gender",js(gender_name(self.state.genders[u]))),
                ("level",ji(p.level)),("nature",ji(set.nature)),("original_item",ji(set.item)),
                ("points",ja(set.points.map(ji))),("ivs",ja(set.ivs.map(ji))),
                ("moves",ja(p.moves.map(ji))),("volatiles",volatiles)])
        }));
        // Ordinary requests reset diagnostic counters before another draw. At
        // interrupted requests every retained occurrence affects continuation.
        let reset=r.phase==1;
        Ok(jo([("schema",js("native-future-extension-v1")),("mons",mons),
            ("terrain",jo([("id",ji(r.terrain)),("duration",ji(r.terrain_turns)),("source",ji(if r.terrain!=0{c.state.terrain_source}else{-1}))])),
            ("weather",ji(r.weather)),("weather_duration",ji(r.weather_turns)),
            ("next_commit_resets_chance",J::Bool(reset)),
            ("continuation_counters",ja([c.state.draw_counter,b.queue_draws,b.residual_draws,c.inert_draws].map(|n|ji(if reset{0}else{n})))),
            ("reward_delivered",J::Bool(b.reward_delivered))]))
    }
    fn chance_json(&self)->Result<J,u32>{let b=self.battle.as_ref().ok_or(4u32)?;
        Ok(ja(b.core.chance_trace.iter().map(|t|jo([("channel",ji(t.channel)),("occurrence",ji(t.occurrence)),("word",ji(t.word))]))))
    }
}
#[no_mangle] pub unsafe extern "C" fn pfs_json(p:*const PreviewPool,index:usize,kind:u32,out:*mut u8,capacity:usize,written:*mut usize)->u32 {
    if p.is_null()||written.is_null()||index>=(&*p).envs.len()||kind>2{return 1;}
    let e=match &(&*p).envs[index]{Some(e)=>e,None=>return 4};
    let value=match kind{0=>e.future(),1=>Ok(js(&format!("{:?}",e))),_=>e.chance_json()};
    let text=match value{Ok(v)=>v.encode(),Err(code)=>return code};
    ptr::write(written,text.len());if out.is_null(){return if capacity==0{0}else{1};}if capacity<text.len(){return 2;}
    ptr::copy_nonoverlapping(text.as_ptr(),out,text.len());0
}
#[cfg(test)]mod future_tests {
    use super::*;
    #[test]fn peek_does_not_consume_and_zero_length_kernel_does_not_record(){unsafe{
        let p=ppv_new(1);let seed=[1,2,3,4];ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,0);
        ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);let e=(&mut *p).envs[0].as_mut().unwrap();let c=&mut e.battle.as_mut().unwrap().core;
        c.chance_trace.clear();let old=c.state.draw_counter;let word=c.word(0);c.consume_gameplay(0);assert!(c.chance_trace.is_empty());
        c.draw(100);assert_eq!(c.state.draw_counter,old+1);assert_eq!(c.chance_trace.len(),1);assert_eq!(c.chance_trace[0].word,word);ppv_free(p);
    }}
    #[test]fn bench_speed_is_initialized_before_first_switch(){unsafe{
        let p=ppv_new(1);let seed=[1,2,3,4];ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,0);
        ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);let c=&(&*p).envs[0].as_ref().unwrap().battle.as_ref().unwrap().core;
        for u in [2,3,8,9]{assert!(!c.state.roster.active.contains(&u));assert_eq!(c.cached_speed[u as usize],c.mon(u as usize).stats[5] as i32);}
        ppv_free(p);
    }}
    #[test]fn hidden_cache_and_trace_are_snapshot_owned(){unsafe{
        let p=ppv_new(2);let seed=[1,2,3,4];ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,0);
        ppv_select(p,0,[0,1,2,3,0,1,2,3].as_ptr(),0);let snap=ppv_snapshot(p,0);ppv_restore(p,1,snap);
        let old=(&*p).envs[1].as_ref().unwrap().clone();let e=(&mut *p).envs[0].as_mut().unwrap();let c=&mut e.battle.as_mut().unwrap().core;
        c.cached_speed[0]+=1;c.draw(100);assert_eq!((&*p).envs[1].as_ref().unwrap(),&old);assert_ne!((&*p).envs[0].as_ref().unwrap(),&old);
        ppv_restore(p,0,snap);assert_eq!((&*p).envs[0].as_ref().unwrap(),&old);ppv_snapshot_free(snap);ppv_free(p);
    }}
}
