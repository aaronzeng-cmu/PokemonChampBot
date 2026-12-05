// Perspective-relative callback journal for the sealed diagnostic cohort.
// This is public event evidence, not a complete knowledge/actor export.
#[derive(Clone,Debug,PartialEq)]
enum JournalArg {
    Text(String), Pokemon(usize,Option<usize>), Of(usize,Option<usize>),
    Health(usize,u32,u32,u32), Details(usize,u32,u32), Side(usize),
}
#[derive(Clone,Debug,PartialEq)]
struct JournalEvent {kind:&'static str,fields:Vec<JournalArg>,turn:u32}
fn jt(s:&str)->JournalArg{JournalArg::Text(s.into())}
impl Dispatch {
    fn jp(&self,u:usize)->JournalArg{JournalArg::Pokemon(u,self.jslot(u))}
    fn jslot(&self,u:usize)->Option<usize>{if self.public_fainted[u]{None}else{self.state.roster.active.iter().position(|&v|v==u as i32)}}
    fn jof(&self,u:usize)->JournalArg{JournalArg::Of(u,self.jslot(u))}
    fn jhealth(&self,u:usize)->JournalArg{let p=self.mon(u);JournalArg::Health(u,p.hp,p.max_hp,p.status)}
    fn jdetails(&self,u:usize)->JournalArg{let p=self.mon(u);JournalArg::Details(u,p.species,p.level)}
    fn je(&mut self,kind:&'static str,fields:Vec<JournalArg>){self.journal.push(JournalEvent{kind,fields,turn:self.state.roster.turn});}
    fn jmove_attr(&mut self,index:usize,attr:&str){
        let fields=&mut self.journal[index].fields;
        if attr=="[still]"{fields[2]=jt("");}fields.push(jt(attr));
    }
    fn jfaints(&mut self){
        let pending=std::mem::take(&mut self.faint_queue);
        for u in pending{if !self.public_fainted[u]{self.je("faint",vec![self.jp(u)]);self.public_fainted[u]=true;}}
    }
}
fn journal_health(own:bool,hp:u32,max:u32,status:u32)->String{
    if hp==0{return "0 fnt".into();}
    let mut s=if own{format!("{}/{}",hp,max)}else{
        let n=(100*hp/max).max(1);let color=if n==20{if hp*5>max{"y"}else{"r"}}else if n==50{if hp*2>max{"g"}else{"y"}}else{""};
        format!("{}/100{}",n,color)
    };let status=match status{1=>"brn",2=>"par",6=>"frz",_=>""};if !status.is_empty(){s.push(' ');s.push_str(status);}s
}
impl PreviewEnv {
    fn journal_start(&mut self){
        self.journal_valid=true;let active=self.battle.as_ref().unwrap().core.state.roster.active;
        for side in 0..2{
            self.public_events[side]=match &self.entry_public[side]{Some(J::Object(m))=>match &m["events"]{J::Array(v)=>v.clone(),_=>unreachable!()},_=>unreachable!()};
            for u in side*6..side*6+6{self.journal_aliases[side][u]=(u%6) as i32;}
            for i in 0..2{self.journal_aliases[side][active[(1-side)*2+i] as usize]=i as i32;}
        }self.journal_cursor=self.battle.as_ref().unwrap().core.journal.len();
    }
    fn journal_ident(&mut self,side:usize,u:usize,slot:Option<usize>)->String{
        let own=u/6==side;
        if self.journal_aliases[side][u]<0{let other=(1-side)*6;self.journal_aliases[side][u]=self.journal_aliases[side][other..other+6].iter().copied().max().unwrap()+1;}
        format!("{}{}:{}{}",if own{"ally"}else{"foe"},slot.map(|s|(s%2).to_string()).unwrap_or_default(),if own{"r"}else{"seen"},self.journal_aliases[side][u])
    }
    fn journal_sync(&mut self){
        if !self.journal_valid{return;}let new=self.battle.as_ref().unwrap().core.journal[self.journal_cursor..].to_vec();
        for ev in new{for side in 0..2{
            let fields=ev.fields.iter().map(|arg|js(&match arg{
                JournalArg::Text(s)=>s.clone(),JournalArg::Pokemon(u,slot)=>self.journal_ident(side,*u,*slot),
                JournalArg::Of(u,slot)=>format!("[of] {}",self.journal_ident(side,*u,*slot)),
                JournalArg::Health(u,hp,max,status)=>journal_health(*u/6==side,*hp,*max,*status),
                JournalArg::Details(u,species,level)=>{let g=gender_name(self.state.genders[*u]);format!("{}, L{}{}",jr_name(0,*species),level,if g.is_empty(){String::new()}else{format!(", {}",g)})},
                JournalArg::Side(s)=>if *s==side{"ally".into()}else{"foe".into()},
            })).collect::<Vec<_>>();
            self.public_events[side].push(jo([("type",js(ev.kind)),("fields",ja(fields)),("turn",ji(ev.turn))]));
        }}self.journal_cursor=self.battle.as_ref().unwrap().core.journal.len();
    }
    fn public_journal(&self,side:usize)->Result<J,u32>{
        if !self.journal_valid||self.state.phase==0{return Err(3);}
        Ok(jo([("schema",js("native-public-journal-v1")),("events",ja(self.public_events[side].clone()))]))
    }
}
#[cfg(test)]mod journal_tests{
    use super::*;
    #[test]fn hp_disclosure_matches_champions_rounding(){
        assert_eq!(journal_health(false,41,200,0),"20/100y");assert_eq!(journal_health(false,40,200,0),"20/100r");
        assert_eq!(journal_health(false,101,200,2),"50/100g par");assert_eq!(journal_health(false,100,200,0),"50/100y");
        assert_eq!(journal_health(false,1,999,0),"1/100");assert_eq!(journal_health(true,41,200,1),"41/200 brn");assert_eq!(journal_health(true,0,200,6),"0 fnt");
    }
}
