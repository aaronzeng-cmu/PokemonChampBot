// Selection sort and forward tie shuffle used by eachEvent and runSwitch.
// This preserves the existing diagnostic channel 10, not a production RNG.
impl Dispatch {
    fn cache_speed(&mut self){for u in self.living(){self.cached_speed[u]=self.speed(u);}}
    fn inert_order(&mut self,include_fainted:bool)->Vec<usize>{
        let xs:Vec<_>=self.state.roster.active.iter().filter_map(|&u|
            if u>=0&&(include_fainted||!self.public_fainted[u as usize]){Some(u as usize)}else{None}).collect();
        self.inert_sort(xs)
    }
    fn accuracy_callbacks(&mut self){
        let xs=self.living().into_iter().filter(|&u|self.mon(u).ability==A_NO_GUARD).collect();
        self.inert_sort(xs);
    }
    fn inert_sort(&mut self,mut xs:Vec<usize>)->Vec<usize>{
        let mut start=0;
        while start<xs.len(){
            let mut best=start;for i in start+1..xs.len(){if self.cached_speed[xs[i]]>self.cached_speed[xs[best]]{best=i;}}
            xs.swap(start,best);let speed=self.cached_speed[xs[start]];let mut end=start+1;
            for i in start+1..xs.len(){if self.cached_speed[xs[i]]==speed{xs.swap(end,i);end+=1;}}
            for i in start..end.saturating_sub(1){
                let word=pm_chance(self.state.seed,self.state.roster.turn,0,0,10,self.inert_draws);self.inert_draws+=1;
                let j=i+uniform(word,(end-i) as u32) as usize;xs.swap(i,j);
            }start=end;
        }xs
    }
    fn update(&mut self){
        for u in self.inert_order(false){let p=self.mon(u);
            if p.hp>0&&p.item==I_SITRUS_BERRY&&p.hp*2<=p.max_hp{
                self.state.roster.mons[u].item=0;self.event(7,u,u,0,I_SITRUS_BERRY);
                self.je("-enditem",vec![self.jp(u),jt("Sitrus Berry"),jt("[eat]")]);
                self.heal(u,p.max_hp/4,I_SITRUS_BERRY,"[from] item: Sitrus Berry");
            }
        }
    }
}
// Private diagnostic counter for comparing callback consumption, never actors.
#[no_mangle]pub unsafe extern "C" fn pjr_inert_draws(p:*const PreviewPool,index:usize)->u32{
    if p.is_null(){return u32::MAX;}
    (&*p).envs.get(index).and_then(|e|e.as_ref()).and_then(|e|e.battle.as_ref()).map(|e|e.core.inert_draws).unwrap_or(u32::MAX)
}
#[cfg(test)]mod journal_order_tests{
    use super::*;
    fn core()->Dispatch{unsafe{
        let p=pb_new(1);let bring=[0,1,2,3,0,1,2,3];assert_eq!(pb_reset(p,0,DISPATCH_SETS.as_ptr(),bring.as_ptr(),77),0);
        let c=(&*p).envs[0].as_ref().unwrap().core.clone();pb_free(p);c
    }}
    #[test]fn tie_shuffle_consumes_one_per_pair_and_keeps_distinct_speeds_ordered(){
        let mut c=core();c.inert_draws=0;c.cached_speed=[100;12];c.cached_speed[0]=200;
        let order=c.inert_order(false);assert_eq!(order[0],0);assert_eq!(c.inert_draws,2);
        c.public_fainted[1]=true;let before=c.inert_draws;assert_eq!(c.inert_order(false).len(),3);assert_eq!(c.inert_draws-before,1);
        let before=c.inert_draws;assert_eq!(c.inert_order(true).len(),4);assert_eq!(c.inert_draws-before,2);
    }
    #[test]fn no_guard_accuracy_handlers_only_draw_on_equal_cached_speed(){
        let mut c=core();c.state.roster.mons[0].ability=A_NO_GUARD;c.state.roster.mons[6].ability=A_NO_GUARD;
        c.cached_speed[0]=100;c.cached_speed[6]=100;c.inert_draws=0;c.accuracy_callbacks();assert_eq!(c.inert_draws,1);
        c.cached_speed[6]=101;c.accuracy_callbacks();assert_eq!(c.inert_draws,1);
    }
    #[test]fn faint_cleanup_resets_cached_speed_and_clone_owns_consumption(){
        let mut c=core();c.state.roster.mons[0].hp=0;c.cached_speed[0]=1;c.faint_cleanup();assert_eq!(c.cached_speed[0],c.mon(0).stats[5] as i32);
        c.cached_speed=[100;12];let original=c.clone();let mut next=c.clone();next.inert_order(true);assert_eq!(c,original);assert_ne!(next.inert_draws,c.inert_draws);
    }
}
