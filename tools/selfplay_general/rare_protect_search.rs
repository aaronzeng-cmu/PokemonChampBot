// Bounded initial-state constraint enumeration. No battle state or runtime input.
// Candidate offset/stride and search bounds are bound by the Python design guard.
fn advance(mut n:u64,k:usize)->u64 {for _ in 0..k{n=n.wrapping_mul(0x5D588B656C078965).wrapping_add(0x269EC3);}n}
fn passing(mut state:u64)->bool {
    for (i,d) in [3u64,9,27,81,243].into_iter().enumerate(){
        if ((state>>32)*d)>>32 !=0{return false;}
        if i!=4{state=advance(state,2);}
    }true
}
fn main(){
    let args:Vec<_>=std::env::args().collect();assert_eq!(args.len(),5);
    let offset:u64=args[1].parse().unwrap();let stride:u64=args[2].parse().unwrap();
    let limit:u64=args[3].parse().unwrap();let max:usize=args[4].parse().unwrap();
    assert!(stride&1==1&&limit>0&&limit<=268435456&&max>0&&max<=8);
    let mut state=advance(offset,12);let delta=advance(stride,12).wrapping_sub(advance(0,12));
    let mut indices=vec![];let mut trials=0;
    for i in 0..limit {trials=i+1;if passing(state){indices.push(i);if indices.len()==max{break;}}state=state.wrapping_add(delta);}
    println!("{{\"trials\":{},\"indices\":{:?},\"limit\":{},\"maximum_witnesses\":{}}}",trials,indices,limit,max);
}
#[cfg(test)]mod tests {use super::*;
    #[test]fn affine_skip_is_exact(){for x in [0,1,2026101663,u64::MAX]{for k in 0..30{let alpha=advance(1,k).wrapping_sub(advance(0,k));assert_eq!(advance(x,k),alpha.wrapping_mul(x).wrapping_add(advance(0,k)));}}}
    #[test]fn gap_two_matches_actual_words(){for x in 0..10000{let mut n=x;let mut expected=true;for ordinal in 0..20{n=advance(n,1);if let Some(i)=[11,13,15,17,19].iter().position(|&v|v==ordinal){expected&=((n>>32)*[3,9,27,81,243][i])>>32==0;}}assert_eq!(passing(advance(x,12)),expected);}}
}
