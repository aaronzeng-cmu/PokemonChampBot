// Explicit opt-in continuous source Gen5 stream; legacy channel execution stays available.
#[derive(Clone,Debug,Default,PartialEq)]
struct Gen5Stream {enabled:bool,seed:[u32;4],words:Vec<u32>}
impl Dispatch {
    fn stream_word(&mut self,legacy:u32)->u32 {
        if !self.gen5.enabled{return legacy;}
        let word=gen5_next(&mut self.gen5.seed);self.gen5.words.push(word);word
    }
}
impl PreviewEnv {
    fn start_stream(&mut self)->Result<(),u32>{
        if !self.continuous{return Ok(());}
        let startup=self.startup_chance()?;
        let seed=std::array::from_fn(|i|startup.get("entry_seed").arr()[i].int() as u32);
        let b=self.battle.as_mut().ok_or(4u32)?;
        b.core.gen5=Gen5Stream{enabled:true,seed,words:vec![]};
        // Synthetic initialization traces precede the opt-in stream. Source
        // startup words are independently replayed, not copied from source.
        b.core.chance_trace.clear();b.core.inert_draws=0;b.core.state.draw_counter=0;
        b.queue_draws=0;b.residual_draws=0;Ok(())
    }
    fn stream_state(&self)->Result<J,u32>{
        if !self.continuous {
            if self.battle.as_ref().map(|b|b.core.gen5!=Gen5Stream::default()).unwrap_or(false){return Err(3);}
            return Ok(jo([("schema",js("native-gen5-stream-v1")),("enabled",J::Bool(false))]));
        }
        let startup=self.startup_chance()?;
        let entry=if self.battle.is_some(){startup.get("entry_seed").clone()}else{J::Null};
        let mut cursor=std::array::from_fn(|i|startup.get(if self.battle.is_some(){"entry_seed"}else{"preview_seed"}).arr()[i].int() as u32);
        let mut words=vec![];
        if let Some(b)=&self.battle {
            if !b.core.gen5.enabled{return Err(3);}
            for &word in &b.core.gen5.words {if gen5_next(&mut cursor)!=word{return Err(3);}words.push(ji(word));}
            if cursor!=b.core.gen5.seed{return Err(3);}
            let trace=&b.core.chance_trace;
            if trace.len()>b.core.gen5.words.len()||trace.iter().zip(&b.core.gen5.words[b.core.gen5.words.len()-trace.len()..]).any(|(t,&w)|t.word!=w||!semantic_valid(t)){return Err(3);}
        }
        Ok(jo([("schema",js("native-gen5-stream-v1")),("enabled",J::Bool(true)),
            ("starting_seed",ja(self.state.seed.map(ji))),("entry_seed",entry),("cursor",ja(cursor.map(ji))),
            ("position",ji(startup.get("draws").arr().len() as u32+words.len() as u32)),("post_entry_words",ja(words))]))
    }
}
#[no_mangle]pub unsafe extern "C" fn pgn_enable(p:*mut PreviewPool,index:usize)->u32{
    if p.is_null()||index>=(&*p).envs.len(){return 1;}
    let e=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
    if e.state.phase!=0||e.state.revision!=0||e.continuous{return 2;}
    e.continuous=true;0
}
#[cfg(test)]mod gen5_tests {use super::*;
    fn env()->PreviewEnv{unsafe{let p=ppv_new(1);assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0),0);assert_eq!(pgn_enable(p,0),0);let e=(&*p).envs[0].clone().unwrap();ppv_free(p);e}}
    #[test]fn opt_in_is_preview_only_and_atomic(){unsafe{let p=ppv_new(1);ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0);pgn_enable(p,0);let old=(&*p).envs[0].clone();assert_eq!(pgn_enable(p,0),2);assert_eq!((&*p).envs[0],old);ppv_free(p);}}
    #[test]fn preview_stream_is_readonly_and_entry_has_no_synthetic_words(){let mut e=env();let old=e.clone();assert!(e.stream_state().is_ok());assert_eq!(e,old);e.select([0,1,2,3,0,1,2,3],0).unwrap();assert!(e.stream_state().is_ok());assert!(e.semantic_chance().unwrap().arr().is_empty());assert!(e.battle.as_ref().unwrap().core.gen5.enabled);}
    #[test]fn channels_share_one_cursor_and_clone_owns_it(){let mut e=env();e.select([0,1,2,3,0,1,2,3],0).unwrap();let old=e.clone();let b=e.battle.as_mut().unwrap();let mut seed=b.core.gen5.seed;let a=gen5_next(&mut seed);let z=gen5_next(&mut seed);assert_eq!(b.core.draw_role("critical",24),uniform(a,24));assert_eq!(b.named_from(8,2,4),2+uniform(z,2));assert_eq!(b.core.gen5.seed,seed);assert_ne!(e,old);assert!(old.battle.unwrap().core.gen5.words.is_empty());}
    #[test]fn corrupt_cursor_or_words_reject(){let mut e=env();e.select([0,1,2,3,0,1,2,3],0).unwrap();let mut bad=e.clone();bad.battle.as_mut().unwrap().core.gen5.seed[0]^=1;assert_eq!(bad.stream_state(),Err(3));e.battle.as_mut().unwrap().core.gen5.words.push(0);assert_eq!(e.stream_state(),Err(3));}
}
