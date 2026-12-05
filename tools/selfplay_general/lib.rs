//! P3b roster state foundation. No battle transitions or training admission.
//! The fixed-damage P3a engine is a separate, unchanged regression baseline.
use std::ptr;
include!("dex.rs");

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SetInput {
    species:u32, item:u32, ability:u32, nature:u32, gender:u32, level:u32,
    points:[u32;6], ivs:[u32;6], moves:[u32;4],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonState {
    species:u32, base_species:u32, item:u32, original_item:u32, ability:u32, base_ability:u32,
    nature:u32, gender:u32, level:u32, points:[u32;6], ivs:[u32;6],
    moves:[u32;4], pp:[u32;4], max_pp:[u32;4], stats:[u32;6], types:[u32;2],
    stages:[i32;7], hp:u32, max_hp:u32, status:u32, status_turns:u32,
    sleep_turns:u32, toxic_turns:u32, protect:u32, stall_counter:u32, stall_turn:u32,
    active_turns:u32, attacked_this_turn:u32, ability_started:u32, item_started:u32,
    mega_evolved:u32, last_move:u32, damage_this_turn:u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RosterState {
    mons:[MonState;12], active:[i32;4], order:[u32;12], brought:[i32;12],
    turn:u32, phase:u32, revision:u32, mega_used:[u32;2], terrain:u32, terrain_turns:u32,
    weather:u32, weather_turns:u32,
}
pub struct Pool {envs:Vec<Option<RosterState>>}
pub struct Snapshot {state:RosterState}
fn valid(s:&SetInput)->bool {
    s.species>0 && (s.species as usize)<BASE.len() && (s.item as usize)<ITEM_COUNT &&
    s.ability>0 && (s.ability as usize)<ABILITY_COUNT && s.nature>0 && (s.nature as usize)<NATURES.len() &&
    s.gender<=3 && s.level==50 && s.points.iter().all(|&v|v<=32) && s.points.iter().sum::<u32>()<=66 &&
    s.ivs.iter().all(|&v|v<=31) && s.moves[0]>0 &&
    (0..4).all(|i|(s.moves[i] as usize)<PP.len() && (s.moves[i]==0 ||
        (!s.moves[..i].contains(&s.moves[i]) && s.moves[..i].iter().all(|&v|v>0))))
}
fn initialize(s:&SetInput)->MonState {
    let mut stats=[0u32;6]; let nature=NATURES[s.nature as usize];
    for i in 0..6 {
        // Pinned Champions ignores IVs in its fixed-level stat calculation;
        // preserve the supplied IVs nevertheless. Nature math truncates at 16 bits.
        let raw=BASE[s.species as usize][i]+s.points[i]+if i==0 {75}else{20};
        stats[i]=if i>0 && nature[0]==i as i32 {((raw*110)&65535)/100}
            else if i>0 && nature[1]==i as i32 {((raw*90)&65535)/100}else{raw};
    }
    let pp=s.moves.map(|m|PP[m as usize]);
    MonState {species:s.species,base_species:s.species,item:s.item,original_item:s.item,ability:s.ability,base_ability:s.ability,
        nature:s.nature,gender:s.gender,level:s.level,points:s.points,ivs:s.ivs,moves:s.moves,pp,max_pp:pp,stats,
        types:TYPES[s.species as usize],stages:[0;7],hp:stats[0],max_hp:stats[0],status:0,status_turns:0,sleep_turns:0,
        toxic_turns:0,protect:0,stall_counter:0,stall_turn:0,active_turns:0,attacked_this_turn:0,ability_started:0,
        item_started:0,mega_evolved:0,last_move:0,damage_this_turn:0}
}
#[no_mangle] pub extern "C" fn pcg_abi()->u32 {1}
#[no_mangle] pub extern "C" fn pcg_state_size()->usize {std::mem::size_of::<RosterState>()}
#[no_mangle] pub extern "C" fn pcg_set_size()->usize {std::mem::size_of::<SetInput>()}
#[no_mangle] pub extern "C" fn pcg_new(width:usize)->*mut Pool {
    if width==0 || width>4096 {return ptr::null_mut();}
    Box::into_raw(Box::new(Pool{envs:vec![None;width]}))
}
#[no_mangle] pub unsafe extern "C" fn pcg_free(pool:*mut Pool) {if !pool.is_null(){drop(Box::from_raw(pool));}}
#[no_mangle] pub unsafe extern "C" fn pcg_reset(pool:*mut Pool,index:usize,sets:*const SetInput)->u32 {
    if pool.is_null() || sets.is_null() || index>=(&*pool).envs.len() {return 1;}
    let inputs=std::slice::from_raw_parts(sets,12);
    if inputs.iter().any(|s|!valid(s)) {return 2;}
    let state=RosterState{mons:std::array::from_fn(|i|initialize(&inputs[i])),active:[-1;4],
        order:std::array::from_fn(|i|(i%6) as u32),brought:[-1;12],turn:0,phase:0,revision:0,mega_used:[0;2],
        terrain:0,terrain_turns:0,weather:0,weather_turns:0};
    (&mut *pool).envs[index]=Some(state);0
}
#[no_mangle] pub unsafe extern "C" fn pcg_read(pool:*const Pool,index:usize,out:*mut RosterState)->u32 {
    if pool.is_null() || out.is_null() || index>=(&*pool).envs.len(){return 1;}
    if let Some(s)=(&*pool).envs[index] {ptr::write(out,s);0}else{3}
}
#[no_mangle] pub unsafe extern "C" fn pcg_snapshot(pool:*const Pool,index:usize)->*mut Snapshot {
    if pool.is_null() || index>=(&*pool).envs.len(){return ptr::null_mut();}
    (&*pool).envs[index].map(|state|Box::into_raw(Box::new(Snapshot{state}))).unwrap_or(ptr::null_mut())
}
#[no_mangle] pub unsafe extern "C" fn pcg_restore(pool:*mut Pool,index:usize,snap:*const Snapshot)->u32 {
    if pool.is_null() || snap.is_null() || index>=(&*pool).envs.len(){return 1;}
    (&mut *pool).envs[index]=Some((*snap).state);0
}
#[no_mangle] pub unsafe extern "C" fn pcg_snapshot_free(snap:*mut Snapshot){if !snap.is_null(){drop(Box::from_raw(snap));}}

#[cfg(test)] mod tests {
    use super::*;
    fn sample()->SetInput {SetInput{species:1,item:0,ability:1,nature:1,gender:0,level:50,points:[0;6],ivs:[31;6],moves:[1,2,3,4]}}
    #[test] fn four_pp_and_stats_are_initialized() {
        let s=sample();assert!(valid(&s));let m=initialize(&s);
        assert_eq!(m.pp,s.moves.map(|id|PP[id as usize]));assert_eq!(m.hp,m.max_hp);
        assert_eq!(m.types,TYPES[1]);assert_eq!(m.stages,[0;7]);
    }
    #[test] fn invalid_twelfth_set_does_not_mutate_either_team() {unsafe{
        let pool=pcg_new(1);let mut sets=[sample();12];assert_eq!(pcg_reset(pool,0,sets.as_ptr()),0);
        let old=(&*pool).envs[0];sets[0].points[0]=32;sets[11].moves[3]=sets[11].moves[0];
        assert_eq!(pcg_reset(pool,0,sets.as_ptr()),2);assert_eq!((&*pool).envs[0],old);pcg_free(pool);
    }}
    #[test] fn snapshot_is_detached_and_restorable() {unsafe{
        let pool=pcg_new(1);let sets=[sample();12];assert_eq!(pcg_reset(pool,0,sets.as_ptr()),0);
        let snap=pcg_snapshot(pool,0);let old=(&*pool).envs[0];
        (&mut *pool).envs[0].as_mut().unwrap().mons[0].hp=1;
        assert_eq!(pcg_restore(pool,0,snap),0);assert_eq!((&*pool).envs[0],old);
        pcg_snapshot_free(snap);pcg_free(pool);
    }}
}
