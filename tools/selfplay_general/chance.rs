// Trusted lifecycle/semantic diagnostics; neither export is learner-facing.
fn startup_draw(rng:&mut [u32;4],out:&mut Vec<J>,phase:&str,role:&str,uid:i32,from:u32,to:u32)->u32{
    let before=*rng;let word=gen5_next(rng);let result=from+uniform(word,to-from);
    out.push(jo([("phase",js(phase)),("role",js(role)),("uid",ji(uid)),("from",ji(from)),("to",ji(to)),
        ("word",ji(word)),("result",ji(result)),("before",ja(before.map(ji))),("after",ja(rng.map(ji)))]));result
}
fn startup_sort<T:Clone>(xs:&mut [T],key:impl Fn(&T)->(i32,i32),rng:&mut [u32;4],out:&mut Vec<J>,role:&str){
    let mut sorted=0;while sorted+1<xs.len(){let mut indexes=vec![sorted];
        for i in sorted+1..xs.len(){let delta=key(&xs[indexes[0]]).cmp(&key(&xs[i]));
            if delta==std::cmp::Ordering::Greater{indexes=vec![i];}else if delta==std::cmp::Ordering::Equal{indexes.push(i);}}
        for (i,&index) in indexes.iter().enumerate(){xs.swap(sorted+i,index);}let end=sorted+indexes.len();
        for i in sorted..end.saturating_sub(1){let j=startup_draw(rng,out,"entry",role,-1,i as u32,end as u32) as usize;xs.swap(i,j);}sorted=end;
    }
}
impl PreviewEnv {
    fn startup_chance(&self)->Result<J,u32>{
        if self.battle.is_some()&&!self.journal_valid{return Err(3);}
        for side in 0..2{let speeds:Vec<_>=(side*6..side*6+6).map(|u|initialize(&self.state.sets[u]).stats[5]).collect();
            if speeds.iter().enumerate().any(|(i,s)|speeds[..i].contains(s)){return Err(3);}}
        let mut rng=self.state.seed;let mut draws=vec![];
        for u in 0..12{let s=self.state.sets[u];let g=if s.gender!=0{s.gender}else{pv_fixed_gender(s.species)};
            let actual=if g==3{0}else if g!=0{g}else{1+startup_draw(&mut rng,&mut draws,"constructor","gender",u as i32,0,2)};
            if actual!=self.state.genders[u]{return Err(3);}
        }
        if rng!=self.state.construction_rng||draws.len()!=self.state.gender_draws as usize{return Err(3);}
        let preview=rng;
        if self.battle.is_some(){
            if self.state.selected.iter().any(|&u|!(0..6).contains(&u)){return Err(3);}
            for side in 0..2{let xs=&self.state.selected[side*4..side*4+4];if xs.iter().enumerate().any(|(i,x)|xs[..i].contains(x)){return Err(3);}}
            let speed=|u:usize|initialize(&self.state.sets[u]).stats[5] as i32;
            let active=[self.state.selected[0] as usize,self.state.selected[1] as usize,6+self.state.selected[4] as usize,6+self.state.selected[5] as usize];
            let mut actions:Vec<_>=(0..8).map(|i|(i%4,speed((i/4)*6+self.state.selected[i] as usize))).collect();
            startup_sort(&mut actions,|&(p,s)|(p as i32,-s),&mut rng,&mut draws,"team-tie");
            let mut queue:Vec<usize>=vec![];
            for &u in &active{if let Some(first)=queue.iter().position(|&v|speed(v)<=speed(u)){
                let last=queue.iter().position(|&v|speed(v)<speed(u)).unwrap_or(queue.len());
                let at=if first==last{first}else{startup_draw(&mut rng,&mut draws,"entry","entry-insertion",-1,first as u32,(last+1) as u32) as usize};queue.insert(at,u);
            }else{queue.push(u);}}
            let mut order=active.to_vec();startup_sort(&mut order,|&u|(0,-speed(u)),&mut rng,&mut draws,"entry-order");
            // Selected SwitchIn handler effectOrder values are unique. Update
            // still sorts the four original active positions even without a hit.
            if active.iter().any(|&u|self.state.sets[u].ability==A_GRASSY_SURGE){
                let mut terrain=active.to_vec();startup_sort(&mut terrain,|&u|(0,-speed(u)),&mut rng,&mut draws,"entry-terrain");
            }
            let mut updates=active.to_vec();startup_sort(&mut updates,|&u|(0,-speed(u)),&mut rng,&mut draws,"entry-update");
        }
        if draws.len()>24{return Err(3);}
        Ok(jo([("schema",js("native-startup-chance-v1")),("starting_seed",js(&self.state.seed.iter().map(u32::to_string).collect::<Vec<_>>().join(","))),
            ("preview_seed",ja(preview.map(ji))),("entry_seed",if self.battle.is_some(){ja(rng.map(ji))}else{J::Null}),("draws",ja(draws))]))
    }
    fn semantic_chance(&self)->Result<J,u32>{
        if !self.journal_valid{return Err(3);}
        let b=self.battle.as_ref().ok_or(4u32)?;
        if self.state.revision!=b.core.state.roster.revision{return Err(3);}
        // Both lifecycle initialization passes precede post-entry coupling.
        // Their synthetic trace is raw snapshot evidence, not source draws.
        // The first ordinary submission clears it before consuming any word.
        if self.state.revision==1{return Ok(ja([]));}
        if b.core.chance_trace.iter().any(|x|!semantic_valid(x)||x.word!=pm_chance(b.core.state.seed,x.turn,0,0,x.channel,x.occurrence)){return Err(3);}
        Ok(ja(b.core.chance_trace.iter().map(|x|jo([("channel",ji(x.channel)),("occurrence",ji(x.occurrence)),("word",ji(x.word)),
            ("role",js(x.role)),("from",ji(x.range_from)),("to",ji(x.range_to)),("result",ji(x.range_from+uniform(x.word,x.range_to-x.range_from)))]))))
    }
}
fn semantic_valid(x:&FutureDraw)->bool{
    let width=x.range_to.saturating_sub(x.range_from);
    match x.role {
        "target"=>x.channel==7&&x.range_from==0&&(1..=2).contains(&width),
        "accuracy"|"self-drop"|"secondary"=>x.channel==7&&x.range_from==0&&width==100,
        "thaw"=>x.channel==7&&x.range_from==0&&width==4,
        "paralysis"=>x.channel==7&&x.range_from==0&&width==8,
        "protect"=>x.channel==7&&x.range_from==0&&[3,9,27,81,243,729].contains(&width),
        "critical"=>x.channel==7&&x.range_from==0&&width==24,
        "damage"=>x.channel==7&&x.range_from==0&&width==16,
        "static"=>x.channel==7&&x.range_from==0&&width==10,
        "switch-insertion"=>x.channel==7&&width>0&&width<=4&&x.range_to<=12,
        "queue-tie"=>x.channel==8&&width>0&&x.range_to<=12,
        "residual-tie"=>x.channel==9&&width>0&&x.range_to<=64,
        "dispatcher-tie"=>x.channel==10&&width>0&&x.range_to<=4,
        _=>false
    }
}
impl Dispatch {
    fn semantic_last(&mut self,role:&'static str,from:u32,to:u32){let x=self.chance_trace.last_mut().expect("consumed word");x.role=role;x.range_from=from;x.range_to=to;}
    fn draw_role(&mut self,role:&'static str,n:u32)->u32{let v=self.draw(n);self.semantic_last(role,0,n);v}
    fn draw_from(&mut self,role:&'static str,from:u32,to:u32)->u32{let v=self.draw_role(role,to-from);self.semantic_last(role,from,to);from+v}
    fn consume_accuracy(&mut self,n:u32){for _ in 0..n{self.consume_gameplay(1);self.semantic_last("accuracy",0,100);}}
    fn consume_target(&mut self,n:u32,input:&TargetInput){
        let size=if input.kind==3{1}else{(0..4).filter(|&s|s/2!=input.source as usize/2&&input.alive[s]!=0).count() as u32};
        for _ in 0..n{self.consume_gameplay(1);self.semantic_last("target",0,size);}
    }
}
impl NativeBattle {
    fn named_from(&mut self,channel:u32,from:u32,to:u32)->u32{
        let v=self.named(channel,to-from);self.core.semantic_last(if channel==8{"queue-tie"}else{"residual-tie"},from,to);from+v
    }
}
#[no_mangle]pub unsafe extern "C" fn pch_gen5(seed:*mut u32,words:*mut u32,count:usize)->u32{
    if seed.is_null()||words.is_null()||count>4096{return 1;}
    let s=std::slice::from_raw_parts_mut(seed,4);if s.iter().any(|&v|v>65535){return 2;}
    let mut r=[s[0],s[1],s[2],s[3]];for i in 0..count{*words.add(i)=gen5_next(&mut r);}s.copy_from_slice(&r);0
}
#[no_mangle]pub unsafe extern "C" fn pch_range(word:u32,from:u32,to:u32,out:*mut u32)->u32{
    if out.is_null()||to<=from||to-from>2097152{return 2;}*out=from+uniform(word,to-from);0
}
#[no_mangle]pub unsafe extern "C" fn pch_shuffle(seed:*mut u32,items:*mut u32,count:usize)->u32{
    if seed.is_null()||items.is_null()||count>12{return 1;}let s=std::slice::from_raw_parts_mut(seed,4);if s.iter().any(|&v|v>65535){return 2;}
    let mut r=[s[0],s[1],s[2],s[3]];let xs=std::slice::from_raw_parts_mut(items,count);
    for i in 0..count.saturating_sub(1){let j=i+uniform(gen5_next(&mut r),(count-i) as u32) as usize;xs.swap(i,j);}s.copy_from_slice(&r);0
}
#[cfg(test)]mod chance_tests{use super::*;
 fn env()->PreviewEnv{unsafe{let p=ppv_new(1);assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),[1,2,3,4].as_ptr(),42,0),0);let e=(&*p).envs[0].clone().unwrap();ppv_free(p);e}}
 #[test]fn startup_is_readonly_and_constructor_cursor_is_checked(){let e=env();let old=e.clone();assert!(e.startup_chance().is_ok());assert_eq!(e,old);let mut bad=e;bad.state.construction_rng[0]^=1;assert_eq!(bad.startup_chance(),Err(3));}
 #[test]fn omitted_preview_gender_words_are_not_skipped(){let mut e=env();e.select([0,1,2,3,0,1,2,3],0).unwrap();let v=e.startup_chance().unwrap();assert!(v.get("draws").arr().iter().any(|x|x.get("role").text()=="gender"&&[4,5,10,11].contains(&x.get("uid").int())));}
 #[test]fn grassy_terrain_entry_cursor_matches_frozen_reference_prefix(){unsafe{
  let indexes=[11,9,10,7,8,6,1,2,3,5,4,0];let sets=indexes.map(|i|DISPATCH_SETS[i]);let p=ppv_new(1);
  assert_eq!(ppv_reset(p,0,sets.as_ptr(),[56796,38983,45057,27972].as_ptr(),42,0),0);
  assert_eq!(ppv_select(p,0,[4,1,2,0,1,5,4,3].as_ptr(),0),0);let e=(&*p).envs[0].as_ref().unwrap();let v=e.startup_chance().unwrap();
  assert_eq!(v.get("entry_seed"),&ja([22815,19980,30260,39474].map(ji)));
  assert_eq!(v.get("draws").arr().iter().filter(|x|x.get("role").text()=="entry-terrain").count(),1);
  let old=e.clone();assert!(e.semantic_chance().unwrap().arr().is_empty());assert!(!e.chance_json().unwrap().arr().is_empty());assert_eq!(e,&old);ppv_free(p);
 }}
 #[test]fn semantic_bounds_are_owned_and_unclassified_words_reject(){let mut e=env();e.select([0,1,2,3,0,1,2,3],0).unwrap();e.state.revision=2;e.battle.as_mut().unwrap().core.state.roster.revision=2;e.battle.as_mut().unwrap().core.draw_role("critical",24);let old=e.clone();assert!(e.semantic_chance().is_ok());let mut other=e.clone();other.battle.as_mut().unwrap().core.chance_trace.last_mut().unwrap().range_to=0;assert_eq!(other.semantic_chance(),Err(3));assert_eq!(e,old);}
 #[test]fn range_extremes_and_rejections(){unsafe{let mut v=99;assert_eq!(pch_range(0,3,27,&mut v),0);assert_eq!(v,3);pch_range(u32::MAX,3,27,&mut v);assert_eq!(v,26);assert_eq!(pch_range(1,3,3,&mut v),2);assert_eq!(v,26);}}
 #[test]fn gen5_invalid_seed_and_shuffle_do_not_mutate(){unsafe{let mut seed=[65536,0,0,0];let old=seed;let mut words=[7;2];assert_eq!(pch_gen5(seed.as_mut_ptr(),words.as_mut_ptr(),2),2);assert_eq!(seed,old);assert_eq!(words,[7;2]);let mut valid=[1,2,3,4];let mut empty=[9];assert_eq!(pch_shuffle(valid.as_mut_ptr(),empty.as_mut_ptr(),0),0);assert_eq!(valid,[1,2,3,4]);}}
}
