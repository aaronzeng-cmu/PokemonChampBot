// Complete selected static data fingerprint, independent of live reference rows.
include!("dependencies_data.rs");
impl NativeBattle {
    fn accepted_mid_turn(&self)->bool{
        let r=&self.core.state.roster;
        r.phase!=1&&!(r.phase==4&&r.turn>1000&&self.winner==2)
    }
}
impl PreviewEnv {
    fn dependencies_state(&self)->Result<J,u32>{
        if self.battle.is_some()&&!self.journal_valid{return Err(3);}
        Ok(dependencies_static())
    }
}
