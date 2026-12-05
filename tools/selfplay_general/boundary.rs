// Side-local DTOs at every native boundary, and full actors through entry only.
// No reference state or Python/JS projector is accepted by this implementation.
include!("boundary_dex.rs");
use std::collections::BTreeMap;

#[derive(Clone,Debug,PartialEq)]
enum J {Null,Bool(bool),Int(i64),Str(String),Array(Vec<J>),Object(BTreeMap<String,J>)}
fn js(s:&str)->J{J::Str(s.to_owned())}
fn ji(n:impl Into<i64>)->J{J::Int(n.into())}
fn ja(xs:impl IntoIterator<Item=J>)->J{J::Array(xs.into_iter().collect())}
fn jo(xs:impl IntoIterator<Item=(&'static str,J)>)->J{J::Object(xs.into_iter().map(|(k,v)|(k.to_owned(),v)).collect())}
impl J {
    fn encode(&self)->String{match self{Self::Null=>"null".into(),Self::Bool(v)=>v.to_string(),Self::Int(v)=>v.to_string(),
        Self::Str(v)=>jstr(v),Self::Array(xs)=>jarray(xs.iter().map(Self::encode)),
        Self::Object(xs)=>format!("{{{}}}",xs.iter().map(|(k,v)|format!("{}:{}",jstr(k),v.encode())).collect::<Vec<_>>().join(","))}}
    fn object(&mut self)->&mut BTreeMap<String,J>{match self{Self::Object(v)=>v,_=>panic!("internal object")}}
}
fn stat_j(xs:[u32;6],hp:bool)->J {jo([("hp",0),("atk",1),("def",2),("spa",3),("spd",4),("spe",5)].into_iter()
    .filter(|(k,_)|hp||*k!="hp").map(|(k,i)|(k,ji(xs[i]))))}
fn status_name(s:u32)->&'static str{match s{1=>"brn",2=>"par",3=>"psn",4=>"tox",5=>"slp",6=>"frz",7=>"fnt",_=>""}}
fn bd_name(k:u32,n:u32)->&'static str{let name=pv_name(k,n);if !name.is_empty(){name}else if k==4&&n==M_STRUGGLE{"Struggle"}else{bd_label(k,n)}}
fn target_name(t:u32)->&'static str{match t{0=>"normal",1=>"adjacentFoe",2=>"any",3=>"adjacentAlly",4=>"adjacentAllyOrSelf",5=>"self",6=>"allAdjacentFoes",7=>"allAdjacent",13=>"randomNormal",_=>""}}

#[derive(Clone)]struct SideAction{code:u32,kind:u32,slot:u32,target:i32,mega:u32,move_id:u32}
impl SideAction {
    fn json(&self,actor:usize)->J{
        let mut a=jo([("actor_slot",ji(actor as u32)),("code",ji(self.code)),("kind",js(match self.kind{0=>"pass",1=>"move",_=>"switch"}))]);
        let o=a.object();if self.kind==2{o.insert("roster_id".into(),js(&format!("r{}",self.slot)));}
        if self.kind==1 {o.insert("move_slot".into(),ji(self.slot+1));o.insert("move_id".into(),js(bd_id(4,self.move_id)));
            o.insert("target".into(),ji(self.target));o.insert("mechanic".into(),js(if self.mega==0{"none"}else{"mega"}));}a
    }
}
impl PreviewEnv {
    fn own_j(&self,side:usize)->J {
        ja((side*6..side*6+6).map(|u|{let s=self.state.sets[u];let initial=initialize(&s);
            let b=self.battle.as_ref();let brought=b.map(|b|b.core.state.roster.brought.contains(&(u as i32)));
            let p=if brought==Some(true){b.unwrap().core.mon(u)}else{initial};
            let position=b.and_then(|b|b.core.state.roster.active.iter().position(|&x|x==u as i32)).map(|i|i%2);
            let active=position.filter(|_|p.hp>0);
            // checkFainted marks fnt only at the simulator's later checkpoint;
            // a terminal KO may still retain its preceding status internally.
            let status=status_name(p.status);
            let set=jo([("species",js(pv_name(0,s.species))),("item",js(pv_name(1,s.item))),
                ("ability",js(pv_name(2,s.ability))),("moves",ja(s.moves.map(|m|js(pv_name(4,m))))),
                ("nature",js(pv_name(3,s.nature))),("gender",js(gender_name(s.gender))),("level",ji(s.level)),
                ("ivs",stat_j(s.ivs,true)),("stat_system",js("champions_points")),("points",stat_j(s.points,true))]);
            jo([("roster_id",js(&format!("r{}",u%6))),("set",set),("brought",brought.map(J::Bool).unwrap_or(J::Null)),
                ("active_slot",active.map(|i|ji(i as u32)).unwrap_or(J::Null)),("hp",jo([("hp",ji(p.hp)),("max_hp",ji(p.max_hp))])),
                ("status",js(status)),("status_remaining_range",if status.is_empty(){ja([ji(0),ji(0)])}else{ja([J::Null,J::Null])}),
                ("stats",stat_j(p.stats,brought==Some(false))),("item",js(if brought==Some(false){pv_name(1,s.item)}else{bd_id(1,p.item)})),
                ("ability",js(if brought==Some(false){pv_name(2,s.ability)}else{bd_id(2,p.ability)})),
                ("moves",ja((0..4).map(|i|jo([("id",js(bd_id(4,p.moves[i]))),("pp",ji(p.pp[i])),("max_pp",ji(p.max_pp[i]))]))))])
        }))
    }
    fn move_menu(&self,u:usize)->J {
        let b=self.battle.as_ref().unwrap();let p=b.core.mon(u);
        let enabled=|i:usize|p.pp[i]>0&&!(p.moves[i]==M_FAKE_OUT&&b.core.state.active_move_actions[u]>0);
        let struggle=!(0..4).any(enabled);
        let moves=if struggle {ja([jo([("move",js("Struggle")),("id",js("struggle")),("target",js("randomNormal")),("disabled",J::Bool(false))])])}
        else{ja((0..4).map(|i|{let m=p.moves[i];jo([("move",js(bd_name(4,m))),("id",js(bd_id(4,m))),
            ("pp",ji(p.pp[i])),("maxpp",ji(p.max_pp[i])),("target",js(target_name(dispatch_move(m).unwrap().target))),
            ("disabled",J::Bool(!enabled(i)))])}))};
        let mut result=jo([("moves",moves)]);
        if !struggle&&b.core.state.roster.mega_used[u/6]==0&&mega_form(p.species,p.item).is_some(){result.object().insert("canMegaEvo".into(),J::Bool(true));}result
    }
    fn own_menu_j(&self,side:usize)->J {
        let b=match &self.battle{Some(b)=>b,None=>return J::Null};
        if b.core.state.roster.phase!=1{return J::Null;}
        ja((side*2..side*2+2).map(|slot|self.move_menu(b.core.state.roster.active[slot] as usize)))
    }
    fn side_actions(&self,side:usize)->([Vec<SideAction>;2],Vec<[u32;2]>,String){
        let b=self.battle.as_ref().unwrap();let phase=b.core.state.roster.phase;
        if phase==4{return ([vec![],vec![]],vec![],"terminal".into());}
        let forced=phase==2||phase==3;
        let count=b.force[side*2..side*2+2].iter().filter(|&&v|v!=0).count();
        if forced&&count==0{return ([vec![],vec![]],vec![],"wait".into());}
        let bench=b.bench(side);let required=count.min(bench.len());
        let slots=std::array::from_fn(|slot|{
            let u=b.core.state.roster.active[side*2+slot] as usize;let p=b.core.mon(u);let mut xs=vec![];
            let pass=SideAction{code:0,kind:0,slot:0,target:0,mega:0,move_id:0};
            if forced {if b.force[side*2+slot]==0||count>bench.len(){xs.push(pass);}
                if b.force[side*2+slot]!=0 {for &v in &bench{xs.push(SideAction{code:1+(v%6) as u32,kind:2,slot:(v%6) as u32,target:0,mega:0,move_id:0});}}return xs;}
            if p.hp==0{xs.push(pass);return xs;}
            for &v in &bench{xs.push(SideAction{code:1+(v%6) as u32,kind:2,slot:(v%6) as u32,target:0,mega:0,move_id:0});}
            let available:Vec<_>=(0..4).filter(|&i|p.pp[i]>0&&!(p.moves[i]==M_FAKE_OUT&&b.core.state.active_move_actions[u]>0)).collect();
            let struggle=available.is_empty();
            for i in if struggle{vec![0]}else{available} {
                let m=if struggle{M_STRUGGLE}else{p.moves[i]};let t=dispatch_move(m).unwrap().target;
                let targets=if t==0||t==2{vec![-2,-1,1,2].into_iter().filter(|&n|n!= -((slot+1) as i32)).collect()}else{vec![0]};
                let mega=!struggle&&b.core.state.roster.mega_used[side]==0&&mega_form(p.species,p.item).is_some();
                for flag in 0..=mega as u32 {for &target in &targets {
                    xs.push(SideAction{code:7+flag*20+i as u32*5+(target+2) as u32,kind:1,slot:i as u32,target,mega:flag,move_id:m});
                }}
            }xs
        });
        let mut pairs=vec![];
        for a in &slots[0]{for c in &slots[1]{
            if a.kind==2&&c.kind==2&&a.slot==c.slot{continue;}
            if a.mega+c.mega>1{continue;}
            if forced&&((a.kind==2) as usize+(c.kind==2) as usize)!=required{continue;}
            pairs.push([a.code,c.code]);
        }}
        let phase=if !forced{"move"}else if (side*2..side*2+2).any(|s|b.force[s]!=0&&b.core.mon(b.core.state.roster.active[s] as usize).hp>0){"pivot"}else{"replacement"};
        (slots,pairs,phase.into())
    }
    fn request_j(&self,side:usize)->J {
        let mut base=jo([("schema",js("decision-request-v2")),("codec",js("request-slot-v2")),("codec_size",ji(147)),
            ("decision_id",js(&self.state.revision.to_string())),("phase",js("preview")),("requires_action",J::Bool(true))]);
        if self.state.phase==0{base.object().insert("preview_orders".into(),ja(preview_orders().into_iter().map(|xs|ja(xs.map(|n|js(&format!("r{}",n)))))));return base;}
        let (slots,pairs,phase)=self.side_actions(side);let o=base.object();let action=phase!="wait"&&phase!="terminal";
        o.insert("phase".into(),js(&phase));o.insert("requires_action".into(),J::Bool(action));if !action{return base;}
        o.insert("slots".into(),ja(slots.iter().enumerate().map(|(i,xs)|ja(xs.iter().map(|a|a.json(i))))));
        o.insert("legal_pairs".into(),ja(pairs.iter().map(|p|ja(p.map(ji)))));
        let mut mask=[false;147];let mut conditional=BTreeMap::<String,J>::new();
        for p in pairs{mask[p[0] as usize]=true;let entry=conditional.entry(p[0].to_string()).or_insert(J::Array(vec![]));
            if let J::Array(xs)=entry{xs.push(ji(p[1]));}}
        o.insert("first_action_mask".into(),ja(mask.map(J::Bool)));o.insert("conditional_second_actions".into(),J::Object(conditional));base
    }
    fn terminal_j(&self,side:usize)->J {
        match &self.battle{Some(b) if b.core.state.roster.phase==4=>jo([("outcome",js(if b.winner==2{"tie"}else if b.winner==side as i32{"win"}else{"loss"}))]),_=>J::Null}
    }
    fn components(&self,side:usize)->Result<J,u32>{Ok(jo([("schema",js("native-side-components-v1")),
        ("own",self.own_j(side)),("own_menu",self.own_menu_j(side)),("request",self.request_j(side)),("terminal",self.terminal_j(side))]))}
}

// Pinned selection sort and forward Fisher-Yates; unlike a stable sort this
// consumes Gen5 draws for every tied team action, including omitted ordering.
fn entry_sort<T:Clone>(xs:&mut [T],key:impl Fn(&T)->(i32,i32),rng:&mut [u32;4]) {
    let mut sorted=0;while sorted+1<xs.len(){let mut indexes=vec![sorted];
        for i in sorted+1..xs.len(){let delta=key(&xs[indexes[0]]).cmp(&key(&xs[i]));
            if delta==std::cmp::Ordering::Greater{indexes=vec![i];}else if delta==std::cmp::Ordering::Equal{indexes.push(i);}}
        for (i,&index) in indexes.iter().enumerate(){xs.swap(sorted+i,index);}
        let end=sorted+indexes.len();if indexes.len()>1{for i in sorted..end-1{let j=i+uniform(gen5_next(rng),(end-i) as u32) as usize;xs.swap(i,j);}}
        sorted=end;
    }
}
#[derive(Clone)]struct EntryEvent{kind:&'static str,fields:Vec<EntryArg>}
#[derive(Clone)]enum EntryArg{Text(String),Pokemon(usize),Of(usize),Health(usize)}
fn et(s:&str)->EntryArg{EntryArg::Text(s.into())}
impl PreviewEnv {
    fn establish_entry(&mut self){
        let b=self.battle.as_ref().unwrap();let active=b.core.state.roster.active.map(|v|v as usize);
        let speed=|u:usize|initialize(&self.state.sets[u]).stats[5] as i32;
        let mut rng=self.state.construction_rng;
        let mut team_actions:Vec<_>=(0..8).map(|i|(i%4,speed((i/4)*6+self.state.selected[i] as usize))).collect();
        entry_sort(&mut team_actions,|&(pos,s)| (pos as i32,-s),&mut rng);
        // BattleQueue.insertChoice random insertion among equal-speed runSwitch.
        let mut queue:Vec<usize>=vec![];
        for &u in &active {let first=queue.iter().position(|&v|speed(v)<=speed(u));
            if let Some(first)=first{let last=queue.iter().position(|&v|speed(v)<speed(u)).unwrap_or(queue.len());
                let at=if first==last{first}else{first+uniform(gen5_next(&mut rng),(last-first+1) as u32) as usize};queue.insert(at,u);
            }else{queue.push(u);}}
        let mut order=active.to_vec();entry_sort(&mut order,|&u|(0,-speed(u)),&mut rng);
        let mut events:Vec<EntryEvent>=active.iter().map(|&u|EntryEvent{kind:"switch",fields:vec![EntryArg::Pokemon(u),et(&self.details(u)),EntryArg::Health(u)]}).collect();
        // Re-run the native entry callbacks in the independently reconstructed
        // pinned order so trusted numeric history and public evidence agree.
        let native=self.battle.as_mut().unwrap();native.core.history.clear();
        native.core.state.roster.terrain=0;native.core.state.roster.terrain_turns=0;native.core.state.terrain_source=-1;
        for &u in &active{native.core.state.roster.mons[u].stages=[0;7];}native.entry(&order);
        let mut terrain=false;
        for &u in &order {let p=initialize(&self.state.sets[u]);
            if p.ability==A_GRASSY_SURGE&&!terrain{terrain=true;
                events.push(EntryEvent{kind:"-fieldstart",fields:vec![et("move: Grassy Terrain"),et("[from] ability: Grassy Surge"),EntryArg::Of(u)]});}
            if p.ability==A_INTIMIDATE {
                events.push(EntryEvent{kind:"-ability",fields:vec![EntryArg::Pokemon(u),et("Intimidate"),et("boost")]});
                for &v in &active{if u/6==v/6{continue;}
                    events.push(EntryEvent{kind:"-unboost",fields:vec![EntryArg::Pokemon(v),et("atk"),et("1")]});
                    if initialize(&self.state.sets[v]).ability==A_COMPETITIVE{
                        events.push(EntryEvent{kind:"-ability",fields:vec![EntryArg::Pokemon(v),et("Competitive"),et("boost")]});
                        events.push(EntryEvent{kind:"-boost",fields:vec![EntryArg::Pokemon(v),et("spa"),et("2")]});
                    }
                }
            }
        }
        events.push(EntryEvent{kind:"turn",fields:vec![et("1")]});
        // Entry effects commute numerically in this original cohort, but the
        // first terrain setter and appearance/event evidence order still matter.
        for side in 0..2{self.entry_public[side]=Some(self.entry_public_j(side,&events));}
    }
    fn entry_public_j(&self,side:usize,events:&[EntryEvent])->J{
        let b=self.battle.as_ref().unwrap();let active=b.core.state.roster.active.map(|v|v as usize);
        let key=|u:usize|format!("{}:{}",if u/6==side{"ally"}else{"foe"},if u/6==side{format!("r{}",u%6)}else{format!("seen{}",active.iter().filter(|&&v|v/6!=side).position(|&v|v==u).unwrap())});
        let ident=|u:usize|format!("{}{}:{}",if u/6==side{"ally"}else{"foe"},active.iter().position(|&v|v==u).unwrap()%2,key(u).split(':').nth(1).unwrap());
        let fields=|ev:&EntryEvent|ev.fields.iter().map(|arg|match arg{
            EntryArg::Text(s)=>js(s),EntryArg::Pokemon(u)=>js(&ident(*u)),EntryArg::Of(u)=>js(&format!("[of] {}",ident(*u))),
            EntryArg::Health(u)=>{let p=initialize(&self.state.sets[*u]);js(&if *u/6==side{format!("{}/{}",p.hp,p.max_hp)}else{"100/100".into()})}
        }).collect::<Vec<_>>();
        let mut creatures=BTreeMap::new();
        for (appearance,&u) in active.iter().enumerate(){let s=self.state.sets[u];let p=initialize(&s);let k=key(u);let own=u/6==side;
            let mut types=p.types.into_iter().filter(|&t|t!=0).map(|t|{let id=bd_id(5,t);let mut chars=id.chars();js(&format!("{}{}",chars.next().unwrap().to_uppercase(),chars.as_str()))}).collect::<Vec<_>>();
            let mut mon=jo([("id",js(k.split(':').nth(1).unwrap())),("side",js(if own{"ally"}else{"foe"})),
                ("details",js(&self.details(u))),("species",js(pv_name(0,s.species))),("types",ja(types.drain(..))),
                ("hp",jo([("fainted",J::Bool(false)),("fraction",ji(1)),("fraction_interval",if own{J::Null}else{ja([ji(1),ji(1)])}),
                    ("exact",if own{jo([("hp",ji(p.hp)),("max_hp",ji(p.max_hp))])}else{J::Null}),("status",js(""))])),
                ("status",js("")),("status_remaining_range",ja([ji(0),ji(0)])),("item",jo([("known",J::Bool(false)),("value",J::Null)])),
                ("ability",jo([("known",J::Bool(false)),("value",J::Null)])),("moves",ja([])),("move_history",ja([])),
                ("boosts",jo([])),("volatiles",jo([])),("brought_evidence",js("public-appearance")),("identity_uncertain",J::Bool(true)),
                ("prior_appearance",J::Null),("appearance",ji(appearance as u32)),("level",ji(s.level)),
                ("type_evidence",js("public-appearance")),("status_elapsed_upkeeps",ji(0))]);
            let gender=gender_name(self.state.genders[u]);if !gender.is_empty(){mon.object().insert("gender".into(),js(gender));}
            creatures.insert(k,mon);
        }
        let mut public_events:Vec<J>=(0..12).map(|u|jo([("type",js("poke")),("fields",ja([js(if u/6==side{"ally"}else{"foe"}),js(&self.details(u)),js("")])),("turn",ji(0))])).collect();
        let mut terrain=J::Null;
        for event in events{let fs=fields(event);let index=public_events.len();
            let reveal=if event.kind=="-ability"{if let EntryArg::Pokemon(u)=event.fields[0]{Some((u,true))}else{None}}
                else if event.kind=="-fieldstart"{if let EntryArg::Of(u)=event.fields[2]{Some((u,false))}else{None}}else{None};
            if let Some((u,direct))=reveal{let ability=initialize(&self.state.sets[u]).ability;
                let mut value=jo([("known",J::Bool(true)),("value",js(bd_id(2,ability)))]);
                if direct{value.object().insert("revealed".into(),js(bd_id(2,ability)));}
                let m=creatures.get_mut(&key(u)).unwrap().object();m.insert("ability".into(),value.clone());
                let evidence=jo([("kind",js("ability")),("value",value),("appearance",m["appearance"].clone()),
                    ("event_index",ji(index as u32)),("turn",ji(0)),("evidence",ja(fs.clone()))]);
                let entry=m.entry("identity_evidence".into()).or_insert(J::Array(vec![]));if let J::Array(xs)=entry{xs.push(evidence);}
            }
            if event.kind=="-boost"||event.kind=="-unboost"{if let EntryArg::Pokemon(u)=event.fields[0]{
                let m=creatures.get_mut(&key(u)).unwrap().object();let boosts=m.get_mut("boosts").unwrap().object();
                if let (EntryArg::Text(stat),EntryArg::Text(delta))=(&event.fields[1],&event.fields[2]){
                    let old=match boosts.get(stat){Some(J::Int(v))=>*v,_=>0};let delta=delta.parse::<i64>().unwrap();
                    boosts.insert(stat.clone(),ji(old+if event.kind=="-boost"{delta}else{-delta}));}
            }}
            if event.kind=="-fieldstart"{terrain=jo([("id",js("grassyterrain")),("started_turn",ji(0)),("elapsed_upkeeps",ji(0)),("remaining_range",ja([ji(5),ji(8)])),("source",js("public-events"))]);}
            public_events.push(jo([("type",js(event.kind)),("fields",ja(fs)),("turn",ji(if event.kind=="turn"{1}else{0}))]));
        }
        let previews=|s:usize|ja((s*6..s*6+6).map(|u|jo([("details",js(&self.details(u))),("species",js(pv_name(0,self.state.sets[u].species)))])));
        jo([("schema",js("player-knowledge-v2")),("turn",ji(1)),("events",ja(public_events)),("creatures",J::Object(creatures)),
            ("next_appearance",ji(4)),("preview",jo([("ally",previews(side)),("foe",previews(1-side))])),
            ("active",jo([("ally",ja(active[side*2..side*2+2].iter().map(|&u|js(&key(u))))),("foe",ja(active[(1-side)*2..(1-side)*2+2].iter().map(|&u|js(&key(u)))))])),
            ("field",jo([("weather",J::Null),("terrain",terrain),("conditions",jo([]))])),("side_conditions",jo([("ally",jo([])),("foe",jo([]))]))])
    }
    fn entry_view(&self,side:usize)->Result<String,u32>{
        if self.state.revision!=1{return Err(3);}let public=self.entry_public[side].as_ref().ok_or(3u32)?;
        Ok(format!("{{\"observation\":{{\"schema\":\"observation-v1\",\"information_mode\":{},\"turn\":1,\"own\":{},\"public\":{},\"own_menu\":{},\"open_team_sheet\":{},\"terminal\":null}},\"request\":{}}}",
            jstr(if self.state.mode==0{"cts"}else{"ots"}),self.own_j(side).encode(),public.encode(),self.own_menu_j(side).encode(),self.sheet(side),self.request_j(side).encode()))
    }
    fn entry_actor(&self,side:usize)->Result<String,u32>{
        if self.state.revision!=1{return Err(3);}let b=self.battle.as_ref().ok_or(3u32)?;
        let us=side*6..side*6+6;let active=b.core.state.roster.active;let source=|u:usize|{
            if b.core.state.roster.brought.contains(&(u as i32)){b.core.mon(u)}else{initialize(&self.state.sets[u])}};
        let own=jarray(us.clone().map(|u|{let s=self.state.sets[u];let p=source(u);nums([s.species as i32,p.item as i32,p.ability as i32,s.nature as i32,s.gender as i32,s.level as i32,p.hp as i32,p.max_hp as i32,
            b.core.state.roster.brought.contains(&(u as i32)) as i32,active.iter().position(|&v|v==u as i32).map(|i|(i%2) as i32).unwrap_or(-1),p.status as i32])}));
        let stats=jarray(us.clone().map(|u|nums(source(u).stats)));
        let allocations=jarray(us.clone().map(|u|{let s=self.state.sets[u];nums(s.points.into_iter().chain(s.ivs))}));
        let moves=jarray(us.map(|u|{let p=source(u);jarray((0..4).map(|i|nums([p.moves[i],p.pp[i],p.max_pp[i]])))}));
        let public=self.entry_public[side].as_ref().ok_or(3u32)?;let mut foe=vec![];
        if let J::Object(o)=public{if let J::Object(creatures)=&o["creatures"]{for seen in 0..2{
            let p=match &creatures[&format!("foe:seen{}",seen)]{J::Object(p)=>p,_=>unreachable!()};
            let ability=match &p["ability"]{J::Object(a)=>match &a["value"]{J::Str(id)=>bd_number(2,id) as i32,_=>-1},_=>-1};
            let species=match &p["species"]{J::Str(name)=>bd_entry_species(name) as i32,_=>-1};
            foe.push(nums([seen as i32,species,100,100,100,0,seen as i32,-1,ability]));
        }}}
        let preview=jarray(((1-side)*6..(1-side)*6+6).map(|u|nums([self.state.sets[u].species,self.state.sets[u].level,self.state.genders[u]])));
        let sheets=if self.state.mode==0{vec![]}else{self.sheet_indices(side)};
        let sheet=jarray(sheets.iter().map(|&u|{let s=self.state.sets[u];nums([s.species,s.item,s.ability,s.nature,self.state.genders[u],s.level])}));
        let sheet_moves=jarray(sheets.iter().map(|&u|nums(self.sheet_moves(u))));
        let context=jo([("own_menu",self.own_menu_j(side)),("own_status_ranges",ja((0..6).map(|_|ja([ji(0),ji(0)])))),("public",public.clone()),("terminal",J::Null)]).encode();
        let (_,pairs,phase)=self.side_actions(side);
        Ok(format!("{{\"schema\":\"general-doubles-v2\",\"phase\":{},\"revision\":1,\"pairs\":{},\"preview_orders\":[],\"observation\":{{\"own\":{},\"stats\":{},\"allocations\":{},\"own_moves\":{},\"foe\":{},\"foe_moves\":[],\"preview\":{},\"sheet\":{},\"sheet_moves\":{},\"field\":[1,{},0],\"context\":{}}}}}",
            jstr(&phase),jarray(pairs.into_iter().map(nums)),own,stats,allocations,moves,jarray(foe),preview,sheet,sheet_moves,self.state.mode,nums(context.bytes())))
    }
}

// Trusted curated diagnostics only. A patch invalidates the public prefix;
// components remain readable, but no complete actor may be exported afterward.
#[no_mangle] pub unsafe extern "C" fn pbd_patch(p:*mut PreviewPool,index:usize,patch:*const DiagnosticPatch)->u32 {
    if p.is_null()||patch.is_null()||index>=(&*p).envs.len(){return 1;}
    let e=match &mut (&mut *p).envs[index]{Some(e)=>e,None=>return 4};
    let b=match &e.battle{Some(b)=>b.clone(),None=>return 4};
    let mut pool=BattlePool{envs:vec![Some(b)]};let code=pb_patch(&mut pool,0,patch);
    if code!=0{return code;}e.battle=pool.envs.pop().unwrap();e.entry_public=[None,None];0
}

#[cfg(test)]mod boundary_tests{
    use super::*;
    #[test]fn entry_actor_rejects_later_journal_and_snapshot_owns_entry(){unsafe{
        let p=ppv_new(2);let seed=[1,12,13,14];assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,1),0);
        let bring=[1,5,0,2,1,5,0,2];assert_eq!(ppv_select(p,0,bring.as_ptr(),0),0);
        let old=(&*p).envs[0].clone();let snap=ppv_snapshot(p,0);
        let env=(&mut *p).envs[0].as_mut().unwrap();assert!(env.entry_actor(0).is_ok());env.state.revision=2;
        assert_eq!(env.entry_actor(0),Err(3));assert!(env.components(0).is_ok());
        assert_eq!(ppv_restore(p,1,snap),0);assert_eq!((&*p).envs[1],old);ppv_snapshot_free(snap);ppv_free(p);
    }}
    #[test]fn side_components_do_not_read_opponent_hidden_state(){unsafe{
        let p=ppv_new(1);let seed=[1,12,13,14];assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,0),0);
        let bring=[1,5,0,2,1,5,0,2];assert_eq!(ppv_select(p,0,bring.as_ptr(),0),0);
        let env=(&mut *p).envs[0].as_mut().unwrap();let before=env.components(0).unwrap();let actor=env.entry_actor(0).unwrap();
        for u in 6..12{let p=&mut env.battle.as_mut().unwrap().core.state.roster.mons[u];p.hp=1;p.item=0;p.ability=0;p.pp=[0;4];p.stats=[1;6];}
        assert_eq!(before,env.components(0).unwrap());assert_eq!(actor,env.entry_actor(0).unwrap());ppv_free(p);
    }}
    #[test]fn canonical_objects_are_sorted_and_escaped(){let x=jo([("z",js("a\n\"")),("a",ja([J::Null,J::Bool(false)]))]);assert_eq!(x.encode(),"{\"a\":[null,false],\"z\":\"a\\n\\\"\"}");}
}
