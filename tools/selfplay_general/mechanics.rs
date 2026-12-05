//! Prepared P3b rule kernels, ABI 1. These are NOT a battle transition backend.
//! The future dispatcher must resolve event hooks and lifecycle before calling
//! them. No references, callbacks, PRNG state or hidden team data cross this ABI.
use std::{cmp::Ordering, ptr};
include!("mechanics_dex.rs");

#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Action { id:u32, order:u32, priority:i32, speed:i32, sub_order:i32, effect_order:i32 }
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OrderInput { count:u32, actions:[Action;4], draws:[u32;3] }
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OrderOutput { ids:[u32;4], count:u32, draws_used:u32 }
fn compare(a:&Action,b:&Action)->Ordering {
    let order=|v:u32| if v==0 {1u64<<32} else {v as u64};
    order(a.order).cmp(&order(b.order)).then(b.priority.cmp(&a.priority))
        .then(b.speed.cmp(&a.speed)).then(a.sub_order.cmp(&b.sub_order))
        .then(a.effect_order.cmp(&b.effect_order))
}
fn uniform(word:u32,n:u32)->u32 {((word as u64*n as u64)>>32) as u32}
fn order(input:&OrderInput)->Result<OrderOutput,u32> {
    let n=input.count as usize;
    if n>4 || (0..n).any(|i|input.actions[..i].iter().any(|a|a.id==input.actions[i].id)) {return Err(2);}
    let mut a=input.actions; let mut sorted=0; let mut used=0;
    // Match the pinned selection-sort swaps BEFORE shuffling each entire tied
    // group. Pairwise coin flips are biased for three/four-way ties.
    while sorted+1<n {
        let mut next=vec![sorted];
        for i in sorted+1..n {match compare(&a[next[0]],&a[i]) {
            Ordering::Less=>{}, Ordering::Greater=>next=vec![i], Ordering::Equal=>next.push(i),
        }}
        for (i,&index) in next.iter().enumerate() {a.swap(sorted+i,index);}
        for i in sorted..sorted+next.len()-1 {
            let j=i+uniform(input.draws[used],(sorted+next.len()-i) as u32) as usize;
            a.swap(i,j); used+=1;
        }
        sorted+=next.len();
    }
    let mut result=OrderOutput{count:input.count,draws_used:used as u32,..Default::default()};
    for i in 0..n {result.ids[i]=a[i].id;} Ok(result)
}

// Target kinds are an ABI enum bound in mechanics-contract.json, not Dex IDs.
// 0 normal,1 adjacentFoe,2 any,3 adjacentAlly,4 adjacentAllyOrSelf,
// 5 self,6 allAdjacentFoes,7 allAdjacent,8 all,9 allies,
// 10 foeSide,11 allySide,12 allyTeam,13 randomNormal.
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TargetInput {
    source:u32, kind:u32, target_loc:i32, alive:[u32;4], draw:u32,
    tracks_target:u32, original_target:i32,
    // Ordered, eligible RedirectTarget handler results. -1 means no result.
    // The dispatcher supplies these AFTER priority/speed/effect-order sorting.
    redirects:[i32;4],
}
#[repr(C)] #[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetOutput { slots:[i32;4], count:u32, spread:u32, draws_used:u32, redirected:u32 }
fn valid_target(source:usize,target:usize,kind:u32)->bool {
    let own=source/2==target/2; let this=source==target;
    match kind {0|13=>!this,1=>!own,2=>!this,3=>own&&!this,4=>own,_=>false}
}
fn targets(i:&TargetInput)->Result<TargetOutput,u32> {
    if i.source>=4 || i.kind>13 || !(-2..=2).contains(&i.target_loc) || i.alive.iter().any(|&v|v>1) ||
        i.tracks_target>1 || !(-1..4).contains(&i.original_target) ||
        i.redirects.iter().any(|&v|!(-1..4).contains(&v)) || i.alive[i.source as usize]==0 {return Err(2);}
    let s=i.source as usize; let own=s/2*2; let foe=2-own;
    let mut o=TargetOutput{slots:[-1;4],count:0,spread:0,draws_used:0,redirected:0};
    let random_target=|o:&mut TargetOutput|->Option<usize> {
        if matches!(i.kind,4|5|8|11|12) {return Some(s);}
        if i.kind==3 {
            if i.alive[s^1]!=0 {o.draws_used+=1;return Some(s^1);}return None;
        }
        let options:Vec<_>=(foe..foe+2).filter(|&t|i.alive[t]!=0).collect();
        if options.is_empty(){Some(foe)}else{
            o.draws_used+=1;Some(options[uniform(i.draw,options.len() as u32) as usize])
        }
    };
    let loc=i.target_loc;
    let selected=if loc>0 {Some(foe+(loc-1) as usize)} else if loc<0 {Some(own+(-loc-1) as usize)} else {None};
    let mut target=if i.tracks_target!=0 && i.original_target>=0 {
        Some(i.original_target as usize) // all four slots contain active objects, including fainted ones
    } else {
        if matches!(i.kind,0|2|3) && selected==Some(s) {return Ok(o);}
        let chosen=if i.kind!=13 {selected.filter(|&t|valid_target(s,t,i.kind))}else{None};
        if let Some(t)=chosen {
            if i.alive[t]!=0 {Some(t)}else if t/2==s/2 {
                Some(if i.kind==4{s}else{t})
            }else{random_target(&mut o)}
        }else{random_target(&mut o)}
    };
    let mut list=Vec::new();
    match i.kind {
        6=>{for t in foe..foe+2 {if i.alive[t]!=0 {list.push(t);}}},
        7=>{if i.alive[s^1]!=0 {list.push(s^1);} for t in foe..foe+2 {if i.alive[t]!=0 {list.push(t);}}},
        8|9|10|11|12=>{
            if i.kind!=10 {for t in own..own+2 {if i.alive[t]!=0 {list.push(t);}}}
            // Field/side enumeration deliberately includes fainted foe objects.
            if i.kind==8||i.kind==10 {for t in foe..foe+2 {list.push(t);}}
        },
        _=>{
            if target.is_none() || target.map(|t|i.alive[t]==0 && t/2!=s/2).unwrap_or(false) {
                target=random_target(&mut o);
            }
            if let Some(mut t)=target {
                if i.tracks_target==0 {
                    if let Some(&r)=i.redirects.iter().find(|&&r|r>=0) {o.redirected=(t!=r as usize) as u32;t=r as usize;}
                }
                if i.alive[t]!=0 {list.push(t);}
            }
        },
    }
    o.count=list.len() as u32;
    // BattleActions sets spreadHit on a multi-target spread attack BEFORE
    // immunity/accuracy/Protect; a later miss does not remove the reduction.
    o.spread=(matches!(i.kind,6|7) && list.len()>1) as u32;
    for (n,t) in list.into_iter().enumerate(){o.slots[n]=t as i32;} Ok(o)
}

#[derive(Clone,Copy)]
struct Move { power:u32, move_type:u32, physical:bool, ignore_defensive:bool, low_kick:bool,
    accuracy:u32, always:bool, ignore_evasion:bool,
    recoil:[u32;2], heal:[u32;2], primary:[i32;7], self_boosts:[i32;7],
    secondary_chance:i32, secondary_status:u32, secondary_flinch:u32, secondary_boosts:[i32;7] }

// Q12 modifiers use PS rounding (a half rounds DOWN), not language round().
fn modify(v:u32,m:u32)->u32 {((v.wrapping_mul(m) as u64+2047)/4096) as u32}
fn stage(v:u32,b:i32)->u32 {
    let b=b.clamp(-6,6); if b>=0 {v*(2+b as u32)/2} else {v*2/(2-b) as u32}
}
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DamageInput {
    move_id:u32, level:u32, attack:u32, defense:u32, attack_stage:i32, defense_stage:i32,
    attacker_types:[u32;2], defender_types:[u32;2], weight_hg:u32,
    burn:u32, critical:u32, roll:u32, spread:u32, move_type:u32,
    // Prepared event-hook results. Zero means identity (auto for STAB).
    bp_modifier:u32, attack_modifier:u32, defense_modifier:u32, weather_modifier:u32,
    stab_modifier:u32, final_modifier:u32, ignore_type_immunity:u32, ignore_burn:u32, effect_block:u32,
}
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DamageOutput { damage:u32, base_power:u32, attack:u32, defense:u32, type_mod:i32, immune:u32 }
fn damage(i:&DamageInput)->Result<DamageOutput,u32> {
    let m=move_data(i.move_id).ok_or(3u32)?;
    if m.power==0&&!m.low_kick {return Err(3);}
    if !(1..=100).contains(&i.level) || !(1..=65535).contains(&i.attack) || !(1..=65535).contains(&i.defense) ||
        !(-6..=6).contains(&i.attack_stage) || !(-6..=6).contains(&i.defense_stage) || i.roll>15 ||
        [i.burn,i.critical,i.spread,i.ignore_type_immunity,i.ignore_burn,i.effect_block].iter().any(|&v|v>1) ||
        [i.bp_modifier,i.attack_modifier,i.defense_modifier,i.weather_modifier,i.stab_modifier,i.final_modifier].iter().any(|&v|v>65535) ||
        i.move_type as usize>=TYPE_CHART.len() ||
        i.attacker_types.iter().chain(&i.defender_types).any(|&v|v as usize>=TYPE_CHART.len()) ||
        i.attacker_types[0]==0 || i.defender_types[0]==0 {return Err(2);}
    let mut o=DamageOutput::default();
    let mt=if i.move_type==0 {m.move_type}else{i.move_type} as usize;
    for &t in &i.defender_types {if t!=0 {
        let value=TYPE_CHART[t as usize][mt];
        if value==3 && i.ignore_type_immunity==0 {o.immune=1;}
        else if value==1 {o.type_mod+=1;}else if value==2 {o.type_mod-=1;}
    }}
    if i.effect_block!=0 {o.immune=1;}
    if o.immune!=0 {return Ok(o);}
    let identity=|v:u32|if v==0 {4096}else{v};
    let mut power=if m.low_kick {match i.weight_hg {0..=99=>20,100..=249=>40,250..=499=>60,500..=999=>80,1000..=1999=>100,_=>120}} else {m.power};
    power=modify(power,identity(i.bp_modifier)).max(1);o.base_power=power;
    let ab=if i.critical!=0 && i.attack_stage<0 {0}else{i.attack_stage};
    let db=if m.ignore_defensive || (i.critical!=0 && i.defense_stage>0) {0}else{i.defense_stage};
    o.attack=modify(stage(i.attack,ab),identity(i.attack_modifier));
    o.defense=modify(stage(i.defense,db),identity(i.defense_modifier));
    // Division by zero becomes Infinity/NaN, then dex.trunc returns zero in JS.
    let base=if o.defense==0 {0}else{((2*i.level/5+2).wrapping_mul(power).wrapping_mul(o.attack)/o.defense)/50};
    let mut d=base+2;
    if i.spread!=0 {d=modify(d,3072);}
    d=modify(d,identity(i.weather_modifier));
    if i.critical!=0 {d=d.wrapping_mul(3)/2;}
    d=d.wrapping_mul(100-i.roll)/100;
    let stab=if i.stab_modifier!=0 {i.stab_modifier}
        else if mt!=TYPELESS_ID && i.attacker_types.contains(&(mt as u32)) {6144}else{4096};
    d=modify(d,stab);
    for _ in 0..o.type_mod.max(0) {d=d.wrapping_mul(2);}
    for _ in 0..(-o.type_mod).max(0) {d/=2;}
    if i.burn!=0 && m.physical && i.ignore_burn==0 {d=modify(d,2048);}
    d=modify(d,identity(i.final_modifier));
    o.damage=d.max(1)&65535;Ok(o)
}

#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AccuracyInput { move_id:u32, accuracy_stage:i32, evasion_stage:i32, draw:u32, force_hit:u32,
    pre_modifier:u32, post_accuracy:u32, post_override:u32 }
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AccuracyOutput { accuracy:u32, hit:u32, draws_used:u32 }
fn accuracy(i:&AccuracyInput)->Result<AccuracyOutput,u32> {
    let m=move_data(i.move_id).ok_or(3u32)?;
    if !(-6..=6).contains(&i.accuracy_stage) || !(-6..=6).contains(&i.evasion_stage) ||
        i.force_hit>1 || i.pre_modifier>65535 || i.post_accuracy>10000 || i.post_override>1 {return Err(2);}
    if m.always || i.force_hit!=0 {return Ok(AccuracyOutput{accuracy:0,hit:1,draws_used:0});}
    let mut a=modify(m.accuracy,if i.pre_modifier==0{4096}else{i.pre_modifier});
    let b=(i.accuracy_stage-if m.ignore_evasion{0}else{i.evasion_stage}).clamp(-6,6);
    a=if b>0 {a*(3+b as u32)/3}else if b<0 {a*3/(3-b) as u32}else{a};
    if i.post_override!=0 {a=i.post_accuracy;}
    Ok(AccuracyOutput{accuracy:a,hit:(uniform(i.draw,100)<a) as u32,draws_used:1})
}

// Effect proposals, not status/volatile lifecycle. The dispatcher must run
// TryHit/AfterHit/SetStatus/Boost/ModifySecondaries, survivor and HP checks.
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EffectInput { move_id:u32, secondary:u32, draw:u32, stages:[i32;7], self_stages:[i32;7], blocked:u32 }
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EffectOutput { stages:[i32;7], self_stages:[i32;7], status:u32, flinch:u32, triggered:u32, draws_used:u32 }
fn effects(i:&EffectInput)->Result<EffectOutput,u32> {
    let m=move_data(i.move_id).ok_or(3u32)?;
    if i.secondary>1 || i.blocked>1 || i.stages.iter().chain(&i.self_stages).any(|v|!(-6..=6).contains(v)){return Err(2);}
    let mut o=EffectOutput{stages:i.stages,self_stages:i.self_stages,..Default::default()};
    if i.blocked!=0 {return Ok(o);}
    if i.secondary!=0 {
        if m.secondary_chance<0 {return Ok(o);}
        o.draws_used=1;
        if uniform(i.draw,100)>=m.secondary_chance as u32 {return Ok(o);}
        o.triggered=1;o.status=m.secondary_status;o.flinch=m.secondary_flinch;
        for n in 0..7 {o.stages[n]=(i.stages[n]+m.secondary_boosts[n]).clamp(-6,6);}
    } else {
        o.triggered=(m.primary.iter().chain(&m.self_boosts).any(|&v|v!=0)) as u32;
        o.draws_used=m.self_boosts.iter().any(|&v|v!=0) as u32;
        for n in 0..7 {o.stages[n]=(i.stages[n]+m.primary[n]).clamp(-6,6);
            o.self_stages[n]=(i.self_stages[n]+m.self_boosts[n]).clamp(-6,6);}
    }
    Ok(o)
}
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HpInput { move_id:u32, healing:u32, hp:u32, max_hp:u32, damage_dealt:u32, blocked:u32 }
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HpOutput { hp:u32, requested:u32, actual:u32 }
fn hp_change(i:&HpInput)->Result<HpOutput,u32> {
    let m=move_data(i.move_id).ok_or(3u32)?;
    if i.healing>1||i.blocked>1||i.hp>i.max_hp||i.max_hp==0||i.max_hp>65535||i.damage_dealt>262140{return Err(2);}
    let f=if i.healing!=0 {m.heal}else{m.recoil}; if f[1]==0 {return Err(3);}
    let mut o=HpOutput{hp:i.hp,..Default::default()};
    let value=if i.healing!=0 {i.max_hp}else{i.damage_dealt};
    o.requested=((2*value*f[0]+f[1])/(2*f[1])).max(if i.healing==0 {1}else{0});
    if i.blocked!=0||i.hp==0{return Ok(o);}
    o.actual=o.requested.min(if i.healing!=0 {i.max_hp-i.hp}else{i.hp});
    o.hp=if i.healing!=0 {i.hp+o.actual}else{i.hp-o.actual};Ok(o)
}

// Named chance version 2: complete identity includes target and occurrence.
// Project default (not an author-disclosed RNG). No sequential hidden PRNG.
fn mix(mut x:u32)->u32 {x^=x>>16;x=x.wrapping_mul(0x7feb352d);x^=x>>15;x=x.wrapping_mul(0x846ca68b);x^(x>>16)}
#[no_mangle] pub extern "C" fn pm_chance(seed:u32,turn:u32,source:u32,target:u32,purpose:u32,occurrence:u32)->u32 {
    mix(seed^mix(turn^0x9e3779b9)^mix(source^0x85ebca6b)^mix(target^0xc2b2ae35)^mix(purpose^0x27d4eb2f)^mix(occurrence^0x165667b1))
}
#[no_mangle] pub extern "C" fn pm_abi()->u32 {1}
#[no_mangle] pub extern "C" fn pm_critical(word:u32,ratio:u32)->u32 {
    match ratio {0=>0,1=>(uniform(word,24)==0) as u32,2=>(uniform(word,8)==0) as u32,
        3=>(uniform(word,2)==0) as u32,4=>1,_=>2}
}
#[no_mangle] pub extern "C" fn pm_size(kind:u32)->usize {match kind {
    0=>std::mem::size_of::<OrderInput>(),1=>std::mem::size_of::<OrderOutput>(),
    2=>std::mem::size_of::<TargetInput>(),3=>std::mem::size_of::<TargetOutput>(),
    4=>std::mem::size_of::<DamageInput>(),5=>std::mem::size_of::<DamageOutput>(),
    6=>std::mem::size_of::<AccuracyInput>(),7=>std::mem::size_of::<AccuracyOutput>(),
    8=>std::mem::size_of::<EffectInput>(),9=>std::mem::size_of::<EffectOutput>(),
    10=>std::mem::size_of::<HpInput>(),11=>std::mem::size_of::<HpOutput>(),_=>0}}
macro_rules! ffi {($name:ident,$input:ty,$output:ty,$f:ident)=>{
    #[no_mangle] pub unsafe extern "C" fn $name(i:*const $input,o:*mut $output)->u32 {
        if i.is_null()||o.is_null(){return 1;}
        match $f(&*i) {Ok(result)=>{ptr::write(o,result);0},Err(code)=>code}
    }
}}
ffi!(pm_order,OrderInput,OrderOutput,order);
ffi!(pm_targets,TargetInput,TargetOutput,targets);
ffi!(pm_damage,DamageInput,DamageOutput,damage);
ffi!(pm_accuracy,AccuracyInput,AccuracyOutput,accuracy);
ffi!(pm_effects,EffectInput,EffectOutput,effects);
ffi!(pm_hp,HpInput,HpOutput,hp_change);

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn all_twenty_four_four_way_orders() {
        let mut found=std::collections::BTreeSet::new();
        for a in 0..4 {for b in 0..3 {for c in 0..2 {
            let i=OrderInput{count:4,actions:std::array::from_fn(|n|Action{id:n as u32,..Default::default()}),
                draws:[(((2*a+1) as u64*(1u64<<32))/8) as u32,(((2*b+1) as u64*(1u64<<32))/6) as u32,
                (((2*c+1) as u64*(1u64<<32))/4) as u32]};
            let o=order(&i).unwrap();assert_eq!(o.draws_used,3);found.insert(o.ids);
        }}}
        assert_eq!(found.len(),24);
    }
    #[test] fn rejected_call_preserves_output_bytes() {unsafe{
        let input=DamageInput{move_id:u32::MAX,..Default::default()};
        let mut out=DamageOutput{damage:123,..Default::default()};let before=out;
        assert_eq!(pm_damage(&input,&mut out),3);assert_eq!(out,before);
    }}
    #[test] fn fainted_ally_is_not_retargeted_to_foe() {
        let i=TargetInput{source:0,kind:0,target_loc:-2,alive:[1,0,1,1],original_target:-1,redirects:[-1;4],..Default::default()};
        assert_eq!(targets(&i).unwrap().count,0);
    }
    #[test] fn half_rounding_is_distinct_for_modifiers() {assert_eq!(modify(3,2048),1);}
    #[test] fn invalid_target_int_min_is_safe() {
        let i=TargetInput{target_loc:i32::MIN,..Default::default()};assert_eq!(targets(&i),Err(2));
    }
}
