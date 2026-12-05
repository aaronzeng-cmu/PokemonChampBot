// Native preview and independent general-doubles-v2 PREVIEW actor projection.
// Includes the frozen lifecycle implementation. Battle actors remain disabled.
include!("preview_dex.rs");

#[repr(C)] #[derive(Clone,Copy,Debug,PartialEq)]
pub struct PreviewState {
    sets:[SetInput;12], genders:[u32;12], seed:[u32;4], construction_rng:[u32;4],
    gender_draws:u32, coupling_seed:u32, mode:u32, phase:u32, revision:u32, selected:[i32;8],
}
#[derive(Clone,Debug,PartialEq)] struct PreviewEnv {state:PreviewState,battle:Option<NativeBattle>}
pub struct PreviewPool {envs:Vec<Option<PreviewEnv>>}
pub struct PreviewSnapshot {env:PreviewEnv}

fn gen5_next(seed:&mut [u32;4])->u32 {
    let mut n=seed.iter().fold(0u64,|n,&v|(n<<16)|v as u64);
    n=n.wrapping_mul(0x5d588b656c078965).wrapping_add(0x269ec3);
    *seed=std::array::from_fn(|i|((n>>(16*(3-i)))&65535) as u32);(n>>32) as u32
}
fn preview_orders()->Vec<[u32;4]> {
    let mut xs=Vec::with_capacity(360);
    for a in 0..6 {for b in 0..6 {if b==a{continue;}for c in 0..6 {if c==a||c==b{continue;}
        for d in 0..6 {if d!=a&&d!=b&&d!=c {xs.push([a,b,c,d]);}}}}}xs
}
// Small JSON writer: data are static pinned names and bounded native integers.
// Object keys are deliberately emitted in canonical lexical order for context.
fn jstr(x:&str)->String {
    let mut out=String::from("\"");for c in x.chars(){match c {'"'=>out.push_str("\\\""),'\\'=>out.push_str("\\\\"),
        '\n'=>out.push_str("\\n"),'\r'=>out.push_str("\\r"),'\t'=>out.push_str("\\t"),c if c<' '=>out.push_str(&format!("\\u{:04x}",c as u32)),_=>out.push(c)}}out.push('"');out
}
fn jarray(xs:impl IntoIterator<Item=String>)->String {format!("[{}]",xs.into_iter().collect::<Vec<_>>().join(","))}
fn nums<T:std::fmt::Display>(xs:impl IntoIterator<Item=T>)->String {jarray(xs.into_iter().map(|v|v.to_string()))}
fn gender_name(g:u32)->&'static str {match g {1=>"M",2=>"F",3=>"N",_=>""}}
fn stat_object(xs:[u32;6],hp:bool)->String {
    let keys=[("atk",1),("def",2),("hp",0),("spa",3),("spd",4),("spe",5)];
    format!("{{{}}}",keys.iter().filter(|(k,_)|hp||*k!="hp").map(|(k,i)|format!("{}:{}",jstr(k),xs[*i])).collect::<Vec<_>>().join(","))
}
impl PreviewEnv {
    fn details(&self,u:usize)->String {
        let s=self.state.sets[u];let g=gender_name(self.state.genders[u]);
        format!("{}, L{}{}",pv_name(0,s.species),s.level,if g.is_empty(){String::new()}else{format!(", {}",g)})
    }
    fn public(&self,side:usize)->String {
        let preview=|s:usize|jarray((s*6..s*6+6).map(|u|format!("{{\"details\":{},\"species\":{}}}",jstr(&self.details(u)),jstr(pv_name(0,self.state.sets[u].species)))));
        let events=jarray((0..12).map(|u|format!("{{\"fields\":[{},{},\"\"],\"turn\":0,\"type\":\"poke\"}}",jstr(if u/6==side{"ally"}else{"foe"}),jstr(&self.details(u)))));
        format!("{{\"active\":{{\"ally\":[null,null],\"foe\":[null,null]}},\"creatures\":{{}},\"events\":{},\"field\":{{\"conditions\":{{}},\"terrain\":null,\"weather\":null}},\"next_appearance\":0,\"preview\":{{\"ally\":{},\"foe\":{}}},\"schema\":\"player-knowledge-v2\",\"side_conditions\":{{\"ally\":{{}},\"foe\":{{}}}},\"turn\":0}}",events,preview(side),preview(1-side))
    }
    fn sheet_indices(&self,side:usize)->Vec<usize> {
        let mut us:Vec<_>=((1-side)*6..(1-side)*6+6).collect();
        // Selected species are distinct; the pinned sheet sorts JSON starting
        // with species using localeCompare. All selected names are ASCII here.
        us.sort_by_key(|&u|pv_name(0,self.state.sets[u].species));us
    }
    fn sheet_moves(&self,u:usize)->Vec<u32> {
        let mut xs=self.state.sets[u].moves.to_vec();xs.sort_by_key(|&m|pv_name(4,m));xs
    }
    fn sheet(&self,side:usize)->String {
        if self.state.mode==0{return String::from("null");}
        jarray(self.sheet_indices(side).into_iter().map(|u|{let s=self.state.sets[u];
            format!("{{\"species\":{},\"item\":{},\"ability\":{},\"moves\":{},\"nature\":{},\"gender\":{},\"level\":{}}}",
                jstr(pv_name(0,s.species)),jstr(pv_name(1,s.item)),jstr(pv_name(2,s.ability)),
                jarray(self.sheet_moves(u).into_iter().map(|m|jstr(pv_name(4,m)))),jstr(pv_name(3,s.nature)),
                jstr(gender_name(self.state.genders[u])),s.level)
        }))
    }
    fn view(&self,side:usize)->Result<String,u32> {
        if self.state.phase!=0{return Err(3);}
        let own=jarray((side*6..side*6+6).map(|u|{let s=self.state.sets[u];let m=initialize(&s);
            let moves=jarray((0..4).map(|i|format!("{{\"id\":{},\"pp\":{},\"max_pp\":{}}}",jstr(pv_id(4,s.moves[i])),m.pp[i],m.max_pp[i])));
            let set=format!("{{\"species\":{},\"item\":{},\"ability\":{},\"moves\":{},\"nature\":{},\"gender\":{},\"level\":{},\"ivs\":{},\"stat_system\":\"champions_points\",\"points\":{}}}",
                jstr(pv_name(0,s.species)),jstr(pv_name(1,s.item)),jstr(pv_name(2,s.ability)),jarray(s.moves.map(|m|jstr(pv_name(4,m)))),
                jstr(pv_name(3,s.nature)),jstr(gender_name(s.gender)),s.level,stat_object(s.ivs,true),stat_object(s.points,true));
            format!("{{\"roster_id\":\"r{}\",\"set\":{},\"brought\":null,\"active_slot\":null,\"hp\":{{\"hp\":{},\"max_hp\":{}}},\"status\":\"\",\"status_remaining_range\":[0,0],\"stats\":{},\"item\":{},\"ability\":{},\"moves\":{}}}",u%6,set,m.hp,m.max_hp,stat_object(m.stats,false),jstr(pv_id(1,s.item)),jstr(pv_id(2,s.ability)),moves)
        }));
        let orders=jarray(preview_orders().into_iter().map(|o|jarray(o.map(|n|format!("\"r{}\"",n)))));
        Ok(format!("{{\"observation\":{{\"schema\":\"observation-v1\",\"information_mode\":{},\"turn\":0,\"own\":{},\"public\":{},\"own_menu\":null,\"open_team_sheet\":{},\"terminal\":null}},\"request\":{{\"schema\":\"decision-request-v2\",\"codec\":\"request-slot-v2\",\"codec_size\":147,\"decision_id\":\"{}\",\"phase\":\"preview\",\"requires_action\":true,\"preview_orders\":{}}}}}",jstr(if self.state.mode==0{"cts"}else{"ots"}),own,self.public(side),self.sheet(side),self.state.revision,orders))
    }
    fn actor(&self,side:usize)->Result<String,u32> {
        if self.state.phase!=0{return Err(3);}
        let us=side*6..side*6+6;
        let own=jarray(us.clone().map(|u|{let s=self.state.sets[u];let m=initialize(&s);
            nums([s.species as i32,s.item as i32,s.ability as i32,s.nature as i32,s.gender as i32,s.level as i32,m.hp as i32,m.max_hp as i32,-1,-1,0])}));
        let stats=jarray(us.clone().map(|u|nums(initialize(&self.state.sets[u]).stats)));
        let allocations=jarray(us.clone().map(|u|{let s=self.state.sets[u];nums(s.points.into_iter().chain(s.ivs))}));
        let moves=jarray(us.map(|u|{let s=self.state.sets[u];let m=initialize(&s);jarray((0..4).map(|i|nums([s.moves[i],m.pp[i],m.max_pp[i]])))}));
        let preview=jarray(((1-side)*6..(1-side)*6+6).map(|u|nums([self.state.sets[u].species,self.state.sets[u].level,self.state.genders[u]])));
        let sheets=if self.state.mode==0{vec![]}else{self.sheet_indices(side)};
        let sheet=jarray(sheets.iter().map(|&u|{let s=self.state.sets[u];nums([s.species,s.item,s.ability,s.nature,self.state.genders[u],s.level])}));
        let sheet_moves=jarray(sheets.iter().map(|&u|nums(self.sheet_moves(u))));
        let context=format!("{{\"own_menu\":null,\"own_status_ranges\":[[0,0],[0,0],[0,0],[0,0],[0,0],[0,0]],\"public\":{},\"terminal\":null}}",self.public(side));
        Ok(format!("{{\"schema\":\"general-doubles-v2\",\"phase\":\"preview\",\"revision\":{},\"pairs\":[],\"preview_orders\":{},\"observation\":{{\"own\":{},\"stats\":{},\"allocations\":{},\"own_moves\":{},\"foe\":[],\"foe_moves\":[],\"preview\":{},\"sheet\":{},\"sheet_moves\":{},\"field\":[0,{},0],\"context\":{}}}}}",self.state.revision,jarray(preview_orders().into_iter().map(nums)),own,stats,allocations,moves,preview,sheet,sheet_moves,self.state.mode,nums(context.bytes())))
    }
    fn select(&mut self,orders:[u32;8],revision:u32)->Result<(),u32> {
        if revision!=self.state.revision{return Err(6);}if self.state.phase!=0{return Err(2);}
        for s in 0..2 {let xs=&orders[s*4..s*4+4];if xs.iter().enumerate().any(|(i,&v)|v>=6||xs[..i].contains(&v)){return Err(2);}}
        // Use the frozen native lifecycle initializer, never a reference route.
        let mut pool=BattlePool{envs:vec![None]};
        let code=unsafe{pb_reset(&mut pool,0,self.state.sets.as_ptr(),orders.as_ptr(),self.state.coupling_seed)};
        if code!=0{return Err(code);}let mut battle=pool.envs.pop().unwrap().unwrap();
        self.state.phase=1;self.state.revision+=1;self.state.selected=orders.map(|v|v as i32);
        battle.core.state.roster.revision=self.state.revision;self.battle=Some(battle);Ok(())
    }
}
#[no_mangle] pub extern "C" fn ppv_abi()->u32{1}
#[no_mangle] pub extern "C" fn ppv_size()->usize{std::mem::size_of::<PreviewState>()}
#[no_mangle] pub extern "C" fn ppv_new(width:usize)->*mut PreviewPool {
    if width==0||width>4096{return ptr::null_mut();}Box::into_raw(Box::new(PreviewPool{envs:vec![None;width]}))
}
#[no_mangle] pub unsafe extern "C" fn ppv_free(p:*mut PreviewPool){if !p.is_null(){drop(Box::from_raw(p));}}
#[no_mangle] pub unsafe extern "C" fn ppv_reset(p:*mut PreviewPool,index:usize,sets:*const SetInput,seed:*const u32,coupling_seed:u32,mode:u32)->u32 {
    if p.is_null()||sets.is_null()||seed.is_null()||index>=(&*p).envs.len(){return 1;}
    let xs=std::slice::from_raw_parts(sets,12);let seed=std::slice::from_raw_parts(seed,4);
    if mode>1||seed.iter().any(|&v|v>65535){return 2;}
    for s in 0..2 {let team=&xs[s*6..s*6+6];if !DISPATCH_SETS.chunks(6).any(|original|team.iter().all(|set|original.contains(set))&&team.iter().enumerate().all(|(i,set)|!team[..i].contains(set))){return 3;}}
    let mut state=PreviewState{sets:std::array::from_fn(|i|xs[i]),genders:[0;12],seed:std::array::from_fn(|i|seed[i]),construction_rng:std::array::from_fn(|i|seed[i]),gender_draws:0,coupling_seed,mode,phase:0,revision:0,selected:[-1;8]};
    for u in 0..12 {let s=state.sets[u];let g=if s.gender!=0{s.gender}else{pv_fixed_gender(s.species)};
        state.genders[u]=if g==3 {0}else if g!=0{g}else{state.gender_draws+=1;1+uniform(gen5_next(&mut state.construction_rng),2)};
    }
    (&mut *p).envs[index]=Some(PreviewEnv{state,battle:None});0
}
#[no_mangle] pub unsafe extern "C" fn ppv_read(p:*const PreviewPool,index:usize,out:*mut PreviewState)->u32 {
    if p.is_null()||out.is_null()||index>=(&*p).envs.len(){return 1;}match &(&*p).envs[index]{Some(e)=>{ptr::write(out,e.state);0},None=>4}
}
#[no_mangle] pub unsafe extern "C" fn ppv_json(p:*const PreviewPool,index:usize,side:u32,kind:u32,out:*mut u8,capacity:usize,written:*mut usize)->u32 {
    if p.is_null()||written.is_null()||index>=(&*p).envs.len()||side>1||kind>1{return 1;}
    let e=match &(&*p).envs[index]{Some(e)=>e,None=>return 4};
    let text=match if kind==0{e.view(side as usize)}else{e.actor(side as usize)} {Ok(v)=>v,Err(code)=>return code};
    ptr::write(written,text.len());if out.is_null(){return if capacity==0{0}else{1};}if capacity<text.len(){return 2;}
    ptr::copy_nonoverlapping(text.as_ptr(),out,text.len());0
}
#[no_mangle] pub unsafe extern "C" fn ppv_select(p:*mut PreviewPool,index:usize,orders:*const u32,revision:u32)->u32 {
    if p.is_null()||orders.is_null()||index>=(&*p).envs.len(){return 1;}let e=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
    let xs=std::slice::from_raw_parts(orders,8);let mut next=e.clone();match next.select(std::array::from_fn(|i|xs[i]),revision){Ok(())=>{*e=next;0},Err(code)=>code}
}
#[no_mangle] pub unsafe extern "C" fn ppv_battle_read(p:*const PreviewPool,index:usize,out:*mut BattleState)->u32 {
    if p.is_null()||out.is_null()||index>=(&*p).envs.len(){return 1;}
    match (&*p).envs[index].as_ref().and_then(|e|e.battle.as_ref()){Some(b)=>{ptr::write(out,b.state());0},None=>4}
}
#[no_mangle] pub unsafe extern "C" fn ppv_step(p:*mut PreviewPool,index:usize,choices:*const BattleChoice,revision:u32)->u32 {
    if p.is_null()||choices.is_null()||index>=(&*p).envs.len(){return 1;}let e=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
    let mut next=e.clone();let b=match next.battle.as_mut(){Some(b)=>b,None=>return 4};let cs=std::slice::from_raw_parts(choices,4);
    match b.step([cs[0],cs[1],cs[2],cs[3]],revision){Ok(())=>{next.state.phase=b.core.state.roster.phase;next.state.revision=b.core.state.roster.revision;*e=next;0},Err(code)=>code}
}
#[no_mangle] pub unsafe extern "C" fn ppv_reward(p:*mut PreviewPool,index:usize,out:*mut i32)->u32 {
    if p.is_null()||out.is_null()||index>=(&*p).envs.len(){return 1;}
    let b=match (&mut *p).envs[index].as_mut().and_then(|e|e.battle.as_mut()){Some(b)=>b,None=>return 4};
    let reward=if b.core.state.roster.phase==4&&!b.reward_delivered{b.reward_delivered=true;match b.winner{0=>1,1=>-1,_=>0}}else{0};ptr::write(out,reward);ptr::write(out.add(1),-reward);0
}
#[no_mangle] pub unsafe extern "C" fn ppv_history_len(p:*const PreviewPool,index:usize)->usize {
    if p.is_null()||index>=(&*p).envs.len(){return 0;}(&*p).envs[index].as_ref().and_then(|e|e.battle.as_ref()).map(|b|b.core.history.len()).unwrap_or(0)
}
#[no_mangle] pub unsafe extern "C" fn ppv_history(p:*const PreviewPool,index:usize,out:*mut DispatchEvent,capacity:usize)->u32 {
    if p.is_null()||out.is_null()||index>=(&*p).envs.len(){return 1;}let e=match &(&*p).envs[index]{Some(e)=>e,None=>return 4};
    let xs=e.battle.as_ref().map(|b|b.core.history.as_slice()).unwrap_or(&[]);
    if capacity<xs.len(){return 2;}ptr::copy_nonoverlapping(xs.as_ptr(),out,xs.len());0
}
#[no_mangle] pub unsafe extern "C" fn ppv_snapshot(p:*const PreviewPool,index:usize)->*mut PreviewSnapshot {
    if p.is_null()||index>=(&*p).envs.len(){return ptr::null_mut();}(&*p).envs[index].as_ref().map(|e|Box::into_raw(Box::new(PreviewSnapshot{env:e.clone()}))).unwrap_or(ptr::null_mut())
}
#[no_mangle] pub unsafe extern "C" fn ppv_restore(p:*mut PreviewPool,index:usize,s:*const PreviewSnapshot)->u32 {
    if p.is_null()||s.is_null()||index>=(&*p).envs.len(){return 1;}(&mut *p).envs[index]=Some((*s).env.clone());0
}
#[no_mangle] pub unsafe extern "C" fn ppv_snapshot_free(p:*mut PreviewSnapshot){if !p.is_null(){drop(Box::from_raw(p));}}

#[cfg(test)] mod preview_tests {
    use super::*;
    #[test] fn legal_orders_are_complete_unique_and_lexical(){let xs=preview_orders();assert_eq!(xs.len(),360);assert_eq!(xs[0],[0,1,2,3]);assert_eq!(xs[359],[5,4,3,2]);assert!(xs.windows(2).all(|w|w[0]<w[1]));}
    #[test] fn preview_transaction_and_snapshot_are_owned(){unsafe{
        let p=ppv_new(2);let seed=[1,2,3,4];assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,1),0);
        let old=(&*p).envs[0].clone();let snap=ppv_snapshot(p,0);let bad=[0,1,2,3,0,1,2,2];
        assert_eq!(ppv_select(p,0,bad.as_ptr(),0),2);assert_eq!((&*p).envs[0],old);
        let good=[0,1,2,3,0,1,2,3];assert_eq!(ppv_select(p,0,good.as_ptr(),0),0);assert_eq!(ppv_restore(p,1,snap),0);
        assert_eq!((&*p).envs[1],old);assert_eq!(ppv_select(p,1,good.as_ptr(),0),0);assert_eq!((&*p).envs[0],(&*p).envs[1]);
        ppv_snapshot_free(snap);ppv_free(p);
    }}
    #[test] fn actors_cannot_see_private_opponent_fields(){unsafe{
        for mode in 0..2 {
            let p=ppv_new(1);let seed=[1,2,3,4];assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,mode),0);
            let e=(&mut *p).envs[0].as_mut().unwrap();let before=e.actor(0).unwrap();let view=e.view(0).unwrap();
            e.state.sets[6].points=[0;6];e.state.sets[6].ivs=[0;6];
            if mode==0 {
                e.state.sets[6].item=e.state.sets[7].item;e.state.sets[6].ability=e.state.sets[7].ability;
                e.state.sets[6].nature=e.state.sets[7].nature;e.state.sets[6].moves=e.state.sets[7].moves;
            }
            assert_eq!(before,e.actor(0).unwrap());assert_eq!(view,e.view(0).unwrap());ppv_free(p);
        }
    }}
}
