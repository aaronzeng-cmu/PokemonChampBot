// Diagnostic table coverage. No battle mechanic or learner export is changed.
#[cfg(test)]mod diversity_connected_tests {use super::*;
 fn mid(id:&str)->u32{(0..10000).find(|&n|bd_id(4,n)==id).unwrap()}
 #[test]fn all_three_team_move_payloads_are_typed(){
  for id in [M_TAILWIND,mid("highhorsepower")]{let value=q_move(id).unwrap();assert_eq!(value.get("t"),&js("object"));assert_eq!(value.get("p"),&js("DataMove"));assert_eq!(value.get("v").get("hit"),&qnum(0));}
 }
 #[test]fn pending_type_changer_is_a_full_semantic_difference(){
  let clean=q_move(mid("hypervoice")).unwrap();let mut changed=clean.clone();changed.object().get_mut("v").unwrap().put("typeChangerBoosted",qstr("aerilate"));assert_ne!(changed,clean);
 }
 #[test]fn diagnostic_move_table_owns_each_copy(){
  let a=q_move(M_TAILWIND).unwrap();let mut b=q_move(M_TAILWIND).unwrap();b.object().get_mut("v").unwrap().put("priority",qnum(99));assert_eq!(a,q_move(M_TAILWIND).unwrap());assert_ne!(a,b);
 }
}
