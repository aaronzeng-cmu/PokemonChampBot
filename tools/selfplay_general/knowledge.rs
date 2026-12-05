// Persistent player knowledge consumes only relative public journal values.
// Neither reducer nor actor projector accepts a trusted opponent or RNG state.
include!("knowledge_dex.rs");
impl J {
    fn get(&self,k:&str)->&J {match self{Self::Object(m)=>m.get(k).unwrap_or(&J::Null),_=>&J::Null}}
    fn arr(&self)->&[J]{match self{Self::Array(xs)=>xs,_=>&[]}}
    fn text(&self)->&str{match self{Self::Str(s)=>s,_=>""}}
    fn int(&self)->i64{match self{Self::Int(n)=>*n,_=>0}}
    fn put(&mut self,k:&str,v:J){self.object().insert(k.into(),v);}
    fn push(&mut self,v:J){if let Self::Array(xs)=self{xs.push(v)}else{panic!("internal array")}}
}
fn pk_id(s:&str)->String{s.to_ascii_lowercase().chars().filter(char::is_ascii_alphanumeric).collect()}
fn pk_number(n:f64)->J {assert!(n.is_finite());if n.fract()==0.0{ji(n as i64)}else{J::Number(n.to_string())}}
fn pk_unknown()->J{jo([("known",J::Bool(false)),("value",J::Null)])}
fn pk_entity(s:&str)->Option<(String,String,Option<usize>)>{
    let (head,id)=s.split_once(':')?;
    let side=if head.starts_with("ally"){"ally"}else if head.starts_with("foe"){"foe"}else{return None};
    if !(id.starts_with('r')||id.starts_with("seen")){return None;}
    let slot=head[side.len()..].parse::<usize>().ok();
    Some((format!("{}:{}",side,id),side.into(),slot))
}
fn pk_ensure(k:&mut J,s:&str)->Option<(String,String,Option<usize>)>{
    let e=pk_entity(s)?;let cs=k.object().get_mut("creatures").unwrap().object();
    cs.entry(e.0.clone()).or_insert_with(||jo([("id",js(e.0.split(':').nth(1).unwrap())),("side",js(&e.1)),
        ("details",J::Null),("species",J::Null),("types",J::Null),("hp",J::Null),("status",J::Null),
        ("status_remaining_range",ja([J::Null,J::Null])),("item",pk_unknown()),("ability",pk_unknown()),
        ("moves",ja([])),("move_history",ja([])),("boosts",jo([])),("volatiles",jo([])),
        ("brought_evidence",js("public-appearance")),("identity_uncertain",J::Bool(true))]));Some(e)
}
fn pk_details(m:&mut J,s:&str)->Result<(),u32>{
    let species=s.split(',').next().ok_or(3u32)?;let types=pk_types(species).ok_or(3u32)?;
    m.put("details",js(s));m.put("species",js(species));m.put("types",ja(types.iter().map(|t|js(t))));
    for t in s.split(", ").skip(1){if let Some(n)=t.strip_prefix('L'){m.put("level",ji(n.parse::<i64>().map_err(|_|3u32)?));}
        if matches!(t,"M"|"F"|"N"){m.put("gender",js(t));}}
    m.put("type_evidence",js("public-appearance"));Ok(())
}
fn pk_hp(s:&str,foe:bool)->Result<J,u32>{
    if s.contains("fnt"){return Ok(jo([("fainted",J::Bool(true)),("fraction",ji(0)),("fraction_interval",ja([ji(0),ji(0)])),("exact",J::Null),("status",J::Null)]));}
    let mut tokens=s.split(' ');let health=tokens.next().ok_or(3u32)?;let status=tokens.next().unwrap_or("");
    let (n,d)=health.split_once('/').ok_or(3u32)?;let n=n.parse::<u32>().map_err(|_|3u32)?;
    let denom=d.trim_end_matches(|c:char|!c.is_ascii_digit()).parse::<u32>().map_err(|_|3u32)?;
    if denom==0||n>denom{return Err(3);}
    let fraction=pk_number(n as f64/denom as f64);
    let interval=if foe&&denom==100 {if n==100{ja([ji(1),ji(1)])}
        else if n==20&&health.ends_with('r')||n==50&&health.ends_with('y'){ja([fraction.clone(),fraction.clone()])}
        else{ja([pk_number(if n==1{0.0}else{n as f64/100.0}),pk_number((n+1) as f64/100.0)])}}else{J::Null};
    Ok(jo([("fainted",J::Bool(false)),("fraction",fraction),("fraction_interval",interval),
        ("exact",if foe{J::Null}else{jo([("hp",ji(n)),("max_hp",ji(denom))])}),("status",js(status))]))
}
fn pk_reveal(m:&mut J,kind:&str,value:J,fields:&J,index:i64,turn:i64){
    let mut row=jo([("kind",js(kind)),("appearance",m.get("appearance").clone()),("event_index",ji(index)),("turn",ji(turn)),("evidence",fields.clone())]);
    row.put(if kind=="move"{"move"}else{"value"},value.clone());
    m.object().entry("identity_evidence".into()).or_insert(ja([])).push(row);
    if kind=="move"{
        if !m.get("moves").arr().contains(&value){m.object().get_mut("moves").unwrap().push(value.clone());}
        let history=jo([("move",value),("turn",ji(turn)),("evidence",fields.clone()),("event_index",ji(index)),("appearance",m.get("appearance").clone())]);
        m.object().get_mut("move_history").unwrap().push(history);
    }else{m.put(kind,value);}
}
fn pk_duration(name:&str,turn:i64)->J{jo([("id",js(&pk_id(name.trim_start_matches("move: ")))),("started_turn",ji(turn)),
    ("elapsed_upkeeps",ji(0)),("remaining_range",ja([ji(5),ji(8)])),("source",js("public-events"))])}
fn pk_tick(c:&mut J){if *c==J::Null{return;}c.put("elapsed_upkeeps",ji(c.get("elapsed_upkeeps").int()+1));
    c.put("remaining_range",ja(c.get("remaining_range").arr().iter().map(|x|if *x==J::Null{J::Null}else{ji((x.int()-1).max(0))})));}
fn pk_ingest(k:&mut J,event:&J)->Result<(),u32>{
    let kind=event.get("type").text();let fields=event.get("fields");let fs=fields.arr();let f=|i:usize|fs.get(i).map(J::text).unwrap_or("");
    // Closed mechanics domain: unknown public semantics invalidate exports.
    if !matches!(kind,"switch"|"move"|"cant"|"faint"|"turn"|"upkeep"|"win"|"tie"|"-damage"|"-heal"|"-status"|"-curestatus"|
        "-boost"|"-unboost"|"-singleturn"|"-activate"|"-enditem"|"-ability"|"detailschange"|"-mega"|"-fieldstart"|"-fieldend"|
        "-fail"|"-miss"|"-immune"|"-crit"|"-supereffective"|"-resisted"){return Err(3);}
    let entity=if matches!(kind,"turn"|"upkeep"|"win"|"tie"|"-fieldstart"|"-fieldend"){None}else{pk_ensure(k,f(0))};
    // Public annotation sources can be previously unseen bench appearances.
    for s in fs.iter().map(J::text){if let Some(s)=s.strip_prefix("[of] "){pk_ensure(k,s);}}
    k.object().get_mut("events").unwrap().push(event.clone());let index=k.get("events").arr().len() as i64-1;let turn=k.get("turn").int();
    if kind=="turn"{let t=f(0).parse::<i64>().map_err(|_|3u32)?;k.put("turn",ji(t));
        for m in k.object().get_mut("creatures").unwrap().object().values_mut(){m.object().get_mut("volatiles").unwrap().object().retain(|_,v|v.get("lifetime").text()!="singleturn"||v.get("started_turn").int()>=t);}return Ok(());}
    if kind=="upkeep"{
        let field=k.object().get_mut("field").unwrap().object();for name in ["weather","terrain"]{pk_tick(field.get_mut(name).unwrap());}
        for c in field.get_mut("conditions").unwrap().object().values_mut(){pk_tick(c);}
        for s in k.object().get_mut("side_conditions").unwrap().object().values_mut(){for c in s.object().values_mut(){pk_tick(c);}}
        let keys:Vec<_>=["ally","foe"].into_iter().flat_map(|s|k.get("active").get(s).arr().iter().cloned()).collect();
        for key in keys{if let Some(m)=k.object().get_mut("creatures").unwrap().object().get_mut(key.text()){
            if !m.get("status").text().is_empty(){m.put("status_elapsed_upkeeps",ji(m.get("status_elapsed_upkeeps").int()+1));}}}
    }
    if matches!(kind,"-fieldstart"|"-fieldend"){
        if f(0)!="move: Grassy Terrain"{return Err(3);}k.object().get_mut("field").unwrap().put("terrain",if kind=="-fieldend"{J::Null}else{pk_duration(f(0),turn)});
    }
    if let Some((key,side,slot))=entity{
        let mut m=k.object().get_mut("creatures").unwrap().object().remove(&key).unwrap();
        match kind{
            "switch"=>{
                if fs.iter().any(|v|matches!(v.text(),"[from] Baton Pass"|"[from] Shed Tail")){return Err(3);}
                let slot=slot.ok_or(3u32)?;if slot>1{return Err(3);}
                let prev=k.get("active").get(&side).arr()[slot].text().to_owned();
                let prior=m.get("appearance")!=&J::Null||!m.get("identity_evidence").arr().is_empty()||m.get("hp")!=&J::Null||m.get("status")!=&J::Null;
                let mut saved=jo([]);for name in ["hp","status","status_elapsed_upkeeps","status_remaining_range","boosts","volatiles","brought_evidence"]{saved.put(name,m.get(name).clone());}
                m.put("prior_appearance",if prior{saved}else{J::Null});m.put("appearance",k.get("next_appearance").clone());k.put("next_appearance",ji(k.get("next_appearance").int()+1));
                if prev!=key{if let Some(old)=k.object().get_mut("creatures").unwrap().object().get_mut(&prev){old.put("boosts",jo([]));old.put("volatiles",jo([]));}}
                pk_details(&mut m,f(1))?;let hp=pk_hp(f(2),side=="foe")?;m.put("status",hp.get("status").clone());m.put("hp",hp);
                m.put("boosts",jo([]));m.put("volatiles",jo([]));m.put("brought_evidence",js("public-appearance"));m.object().remove("reconciled_to");
                if let J::Array(xs)=k.object().get_mut("active").unwrap().object().get_mut(&side).unwrap(){xs[slot]=js(&key);}
                if m.get("status_elapsed_upkeeps")==&J::Null{m.put("status_elapsed_upkeeps",ji(0));}
            },
            "-damage"|"-heal"=>{let hp=pk_hp(f(1),side=="foe")?;m.put("status",hp.get("status").clone());m.put("hp",hp);},
            "faint"=>{m.put("hp",pk_hp("0 fnt",true)?);m.put("volatiles",jo([]));},
            "move"=>pk_reveal(&mut m,"move",js(&pk_id(f(1))),fields,index,turn),
            "-status"|"-curestatus"=>{m.put("status",js(if kind=="-status"{f(1)}else{""}));m.put("status_elapsed_upkeeps",ji(0));},
            "-enditem"|"-ability"=>pk_reveal(&mut m,if kind=="-enditem"{"item"}else{"ability"},jo([("known",J::Bool(true)),("value",js(&if kind=="-enditem"{String::new()}else{pk_id(f(1))})),("revealed",js(&pk_id(f(1))))]),fields,index,turn),
            "detailschange"=>pk_details(&mut m,f(1))?,
            "-boost"|"-unboost"=>{let delta=f(2).parse::<i64>().map_err(|_|3u32)?;let old=m.get("boosts").get(f(1)).int();m.object().get_mut("boosts").unwrap().put(f(1),ji(old+delta*if kind=="-unboost"{-1}else{1}));},
            "-singleturn"=>{if f(1)!="Protect"{return Err(3);}m.object().get_mut("volatiles").unwrap().put("protect",jo([("started_turn",ji(turn)),("lifetime",js("singleturn")),("remaining_range",ja([J::Null,J::Null])),("evidence",fields.clone())]));},
            _=>(),
        }
        m.put("status_remaining_range",if m.get("status").text().is_empty()&&m.get("status")!=&J::Null{ja([ji(0),ji(0)])}else{ja([J::Null,J::Null])});
        if kind=="-activate"{if let Some((tag,value))=f(1).split_once(": "){if matches!(tag,"ability"|"item"){pk_reveal(&mut m,tag,jo([("known",J::Bool(true)),("value",js(&pk_id(value)))]),fields,index,turn);}}}
        if kind=="-mega"{pk_reveal(&mut m,"item",jo([("known",J::Bool(true)),("value",js(&pk_id(f(2))))]),fields,index,turn);}
        k.object().get_mut("creatures").unwrap().object().insert(key,m);
    }
    for value in fs.iter().map(J::text){if let Some(a)=value.strip_prefix("[from] "){
        if let Some((tag,value))=a.split_once(": "){if matches!(tag,"ability"|"item"){
            let source=fs.iter().map(J::text).find_map(|s|s.strip_prefix("[of] ")).unwrap_or(f(0));
            if let Some((key,_,_))=pk_ensure(k,source){let m=k.object().get_mut("creatures").unwrap().object().get_mut(&key).unwrap();
                pk_reveal(m,tag,jo([("known",J::Bool(true)),("value",js(&pk_id(value)))]),fields,index,turn);}
        }}}
    }Ok(())
}
impl PreviewEnv {
    fn knowledge_start(&mut self){self.knowledge=self.entry_public.clone();self.knowledge_cursor=std::array::from_fn(|s|self.public_events[s].len());}
    fn knowledge_sync(&mut self){for side in 0..2{if let Some(mut k)=self.knowledge[side].take(){
        let mut valid=true;for event in &self.public_events[side][self.knowledge_cursor[side]..]{if pk_ingest(&mut k,event).is_err(){valid=false;break;}}
        self.knowledge_cursor[side]=self.public_events[side].len();if valid{self.knowledge[side]=Some(k);}
    }}}
    fn knowledge_view(&self,side:usize)->Result<String,u32>{let public=self.knowledge[side].as_ref().ok_or(3u32)?;
        Ok(format!("{{\"observation\":{{\"schema\":\"observation-v1\",\"information_mode\":{},\"turn\":{},\"own\":{},\"public\":{},\"own_menu\":{},\"open_team_sheet\":{},\"terminal\":{}}},\"request\":{}}}",
            jstr(if self.state.mode==0{"cts"}else{"ots"}),public.get("turn").encode(),self.own_j(side).encode(),public.encode(),self.own_menu_j(side).encode(),self.sheet(side),self.terminal_j(side).encode(),self.request_j(side).encode()))
    }
    fn knowledge_actor(&self,side:usize)->Result<String,u32>{
        let public=self.knowledge[side].as_ref().ok_or(3u32)?;let own=self.own_j(side);let menu=self.own_menu_j(side);let terminal=self.terminal_j(side);let request=self.request_j(side);
        let mut rows=vec![];let mut stats=vec![];let mut allocations=vec![];let mut moves=vec![];
        for p in own.arr(){let s=p.get("set");let code=|kind,v:&J|ji(pk_code(kind,v.text()));
            rows.push(ja([code(0,s.get("species")),code(1,p.get("item")),code(2,p.get("ability")),code(3,s.get("nature")),ji(pk_gender(s.get("gender").text())),s.get("level").clone(),p.get("hp").get("hp").clone(),p.get("hp").get("max_hp").clone(),ji(match p.get("brought"){J::Bool(v)=>*v as i64,_=>-1}),if p.get("active_slot")==&J::Null{ji(-1)}else{p.get("active_slot").clone()},ji(pk_status(p.get("status").text()))]));
            stats.push(ja([p.get("hp").get("max_hp").clone(),p.get("stats").get("atk").clone(),p.get("stats").get("def").clone(),p.get("stats").get("spa").clone(),p.get("stats").get("spd").clone(),p.get("stats").get("spe").clone()]));
            allocations.push(ja(["points","ivs"].into_iter().flat_map(|k|["hp","atk","def","spa","spd","spe"].into_iter().map(move |t|s.get(k).get(t).clone()))));
            moves.push(ja(p.get("moves").arr().iter().map(|m|ja([code(4,m.get("id")),m.get("pp").clone(),m.get("max_pp").clone()]))));
        }
        let mut foes:Vec<_>=match public.get("creatures"){J::Object(cs)=>cs.iter().filter(|(_,m)|m.get("side").text()=="foe").collect(),_=>return Err(3)};
        foes.sort_by_key(|(_,m)|m.get("id").text().trim_start_matches("seen").parse::<i64>().unwrap());
        let mut foe=vec![];let mut foe_moves=vec![];
        for (key,m) in foes {let seen=m.get("id").text().trim_start_matches("seen").parse::<i64>().map_err(|_|3u32)?;let hp=m.get("hp");let interval=hp.get("fraction_interval").arr();
            let known=|kind,name|{let v=m.get(name);ji(if v.get("known")==&J::Bool(true){pk_code(kind,v.get("value").text()) as i64}else{-1})};
            foe.push(ja([ji(seen),ji(if m.get("species")==&J::Null{-1}else{pk_code(0,m.get("species").text()) as i64}),pk_percent(hp.get("fraction")),interval.first().map(pk_percent).unwrap_or(ji(-1)),interval.get(1).map(pk_percent).unwrap_or(ji(-1)),ji(match hp.get("fainted"){J::Bool(b)=>*b as i64,_=>-1}),ji(public.get("active").get("foe").arr().iter().position(|v|v.text()==key).map(|v|v as i64).unwrap_or(-1)),known(1,"item"),known(2,"ability")]));
            for value in m.get("moves").arr(){foe_moves.push(ja([ji(seen),ji(pk_code(4,value.text()))]));}
        }
        let preview=ja(public.get("preview").get("foe").arr().iter().map(|p|{let ts:Vec<_>=p.get("details").text().split(", ").collect();ja([ji(pk_code(0,p.get("species").text())),ji(ts.iter().find_map(|t|t.strip_prefix('L').and_then(|n|n.parse::<i64>().ok())).unwrap_or(-1)),ji(ts.iter().find(|t|matches!(**t,"M"|"F"|"N")).map(|t|pk_gender(t)).unwrap_or(0))])}));
        let sheets=if self.state.mode==0{vec![]}else{self.sheet_indices(side)};
        let sheet=ja(sheets.iter().map(|&u|{let s=self.state.sets[u];ja([s.species,s.item,s.ability,s.nature,self.state.genders[u],s.level].map(ji))}));
        let sheet_moves=ja(sheets.iter().map(|&u|ja(self.sheet_moves(u).into_iter().map(ji))));
        let context=jo([("public",public.clone()),("own_menu",menu),("terminal",terminal.clone()),("own_status_ranges",ja(own.arr().iter().map(|p|p.get("status_remaining_range").clone())))]).encode();
        let obs=jo([("own",ja(rows)),("stats",ja(stats)),("allocations",ja(allocations)),("own_moves",ja(moves)),("foe",ja(foe)),("foe_moves",ja(foe_moves)),("preview",preview),("sheet",sheet),("sheet_moves",sheet_moves),
            ("field",ja([public.get("turn").clone(),ji(self.state.mode),ji(match terminal.get("outcome").text(){"win"=>1,"loss"=>-1,_=>0})])),("context",ja(context.bytes().map(ji)))]);
        Ok(jo([("schema",js("general-doubles-v2")),("phase",request.get("phase").clone()),("revision",ji(self.state.revision)),("pairs",if request.get("legal_pairs")==&J::Null{ja([])}else{request.get("legal_pairs").clone()}),("preview_orders",ja([])),("observation",obs)]).encode())
    }
}
fn pk_gender(s:&str)->i64{match s{"M"=>1,"F"=>2,"N"=>3,_=>0}}
fn pk_status(s:&str)->i64{match s{"brn"=>1,"par"=>2,"psn"=>3,"tox"=>4,"slp"=>5,"frz"=>6,"fnt"=>7,_=>0}}
fn pk_percent(v:&J)->J{match v{J::Int(n)=>ji(n*100),J::Number(s)=>ji((s.parse::<f64>().unwrap()*100.0).round() as i64),_=>ji(-1)}}

#[cfg(test)]mod knowledge_tests{
    use super::*;
    #[test]fn hp_intervals_preserve_floor_colors_and_exact_privacy(){assert_eq!(pk_hp("20/100r",true).unwrap().get("fraction_interval"),&ja([pk_number(0.2),pk_number(0.2)]));assert_eq!(pk_hp("1/100",true).unwrap().get("fraction_interval"),&ja([ji(0),pk_number(0.02)]));assert_eq!(pk_hp("17/200 brn",false).unwrap().get("exact"),&jo([("hp",ji(17)),("max_hp",ji(200))]));assert!(pk_hp("1/0",true).is_err());}
    #[test]fn unknown_semantics_fail_closed(){let mut k=jo([]);assert_eq!(pk_ingest(&mut k,&jo([("type",js("replace")),("fields",ja([]))])),Err(3));}
    #[test]fn later_exports_ignore_hidden_opponent_truth(){unsafe{for mode in 0..2{
        let p=ppv_new(1);let seed=[1,12,13,14];assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,mode),0);let bring=[1,5,0,2,1,5,0,2];assert_eq!(ppv_select(p,0,bring.as_ptr(),0),0);
        let e=(&mut *p).envs[0].as_mut().unwrap();let mut choices=[BattleChoice::default();4];
        for side in 0..2{let (slots,pairs,_)=e.side_actions(side);for slot in 0..2{let a=slots[slot].iter().find(|a|a.code==pairs[0][slot]).unwrap();choices[side*2+slot]=BattleChoice{kind:a.kind,slot:a.slot,target:a.target,mega:a.mega};}}
        assert_eq!(ppv_step(p,0,choices.as_ptr(),1),0);
        let e=(&mut *p).envs[0].as_mut().unwrap();assert_eq!(e.state.revision,2);let actor=e.knowledge_actor(0).unwrap();let view=e.knowledge_view(0).unwrap();
        for u in 6..12{let b=e.battle.as_mut().unwrap();let m=&mut b.core.state.roster.mons[u];m.hp=1;m.stats=[1;6];m.pp=[0;4];m.item=0;m.ability=0;m.stages=[6;7];}
        assert_eq!(actor,e.knowledge_actor(0).unwrap());assert_eq!(view,e.knowledge_view(0).unwrap());ppv_free(p);
    }}}
    #[test]fn unsupported_event_invalidates_exports_and_snapshot_restores_cursor(){unsafe{
        let p=ppv_new(2);let seed=[1,12,13,14];assert_eq!(ppv_reset(p,0,DISPATCH_SETS.as_ptr(),seed.as_ptr(),42,0),0);let bring=[1,5,0,2,1,5,0,2];assert_eq!(ppv_select(p,0,bring.as_ptr(),0),0);
        let snap=ppv_snapshot(p,0);let old=(&*p).envs[0].clone();let e=(&mut *p).envs[0].as_mut().unwrap();
        for side in 0..2{e.public_events[side].push(jo([("type",js("replace")),("fields",ja([js("foe0:seen0"),js("Zoroark")])),("turn",ji(1))]));}
        e.knowledge_sync();assert_eq!(e.knowledge_view(0),Err(3));assert_eq!(e.knowledge_actor(1),Err(3));assert!(e.components(0).is_ok());
        assert_eq!(ppv_restore(p,1,snap),0);assert_eq!((&*p).envs[1],old);assert!((&*p).envs[1].as_ref().unwrap().knowledge_actor(0).is_ok());ppv_snapshot_free(snap);ppv_free(p);
    }}
}
