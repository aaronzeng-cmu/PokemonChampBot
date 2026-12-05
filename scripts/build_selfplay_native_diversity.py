"""Fork an exact native foundation for one additional, unadmitted training family."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.admission import TrainingCorpus
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json

SOURCES=('scripts/build_selfplay_native_diversity.py','scripts/selfplay_diversity_metadata.js',
    'tools/selfplay_general/diversity.rs','src/doubles/selfplay/diversity.py','config/selfplay/native_diversity.json',
    'config/regulation.py','config/selfplay/p3b.json','scripts/selfplay_mechanics_dex.js','scripts/selfplay_battle_metadata.js')

def transforms():
    """Unique exact anchors make the fork reviewable; never edit the foundation."""
    return {
      'callbacks.rs':[
        ('terrain:J,original_targets:', 'terrain:J,sides:[BTreeMap<String,J>;2],original_targets:'),
        ('terrain:cb_empty(),original_targets:', 'terrain:cb_empty(),sides:std::array::from_fn(|_|BTreeMap::new()),original_targets:')],
      'battle_core.rs':[
        ('(if p.status==2 && p.hp>0 {v/2}else{v}) as i32',
         '(v * if p.hp>0&&self.callbacks.sides[u/6].contains_key("tailwind"){2}else{1} / if p.status==2 && p.hp>0{2}else{1}).min(10000) as i32'),
        ('let target_slot=if md.target==5{slot}', 'let target_slot=if matches!(md.target,5|11){slot}'),
        ('        let mut hit=Vec::new();let mt=',
         '        if m==M_TAILWIND {if !self.tailwind(u){self.jmove_attr(move_index,"[still]");self.je("-fail",vec![self.jp(u)]);}return Ok(());}\n        let mut hit=Vec::new();let mt='),
        ('{T_WATER}else{data.move_type};', '{T_WATER}else if data.move_type==T_NORMAL&&self.mon(u).ability==A_AERILATE{T_FLYING}else{data.move_type};'),
        ('let mut bp=4096;', 'let mut bp=if data.move_type==T_NORMAL&&mt==T_FLYING&&p.ability==A_AERILATE{4915}else{4096};')],
      'battle_loop.rs':[
        ('let t=if kind==5 {a.slot as usize}', 'let t=if matches!(kind,5|11) {a.slot as usize}'),
        ('for slot in 0..4 {let u=self.core.state.roster.active[slot] as usize;let p=self.core.mon(u);let speed=-self.core.speed(u);',
         'for slot in 0..4 {let side=slot/2;if slot%2==0&&self.core.callbacks.sides[side].contains_key("tailwind"){hs.push((26,0,5,side,8));}let u=self.core.state.roster.active[slot] as usize;let p=self.core.mon(u);let speed=-self.core.speed(u);'),
        ('if kind!=7&&self.core.mon(u).hp==0', 'if kind<7&&self.core.mon(u).hp==0'),
        ('                _=>{},\n            }self.core.jfaints();', '                8=>self.core.tailwind_residual(u),\n                _=>{},\n            }self.core.jfaints();')],
      'knowledge.rs':[
        ('"-fail"|"-miss"|"-immune"|"-crit"|"-supereffective"|"-resisted")', '"-fail"|"-miss"|"-immune"|"-crit"|"-supereffective"|"-resisted"|"-sidestart"|"-sideend")'),
        ('"tie"|"-fieldstart"|"-fieldend"){None}', '"tie"|"-fieldstart"|"-fieldend"|"-sidestart"|"-sideend"){None}'),
        ('    if let Some((key,side,slot))=entity{',
         '    if matches!(kind,"-sidestart"|"-sideend"){if !matches!(f(0),"ally"|"foe")||f(1)!="move: Tailwind"{return Err(3);}\n        let side=k.object().get_mut("side_conditions").unwrap().object().get_mut(f(0)).unwrap();\n        if kind=="-sideend"{side.object().remove("tailwind");}else{let mut v=pk_duration(f(1),turn);v.put("remaining_range",ja([ji(4),ji(4)]));side.put("tailwind",v);}}\n    if let Some((key,side,slot))=entity{')],
      'future.rs':[
        ('kind>15{return 1;}', 'kind>16{return 1;}'),
        ('14=>e.semantic_chance(),_=>e.stream_state()', '14=>e.semantic_chance(),15=>e.stream_state(),_=>e.diversity_state()')],
      'boundary.rs':[('7=>"allAdjacent",13=>"randomNormal"','7=>"allAdjacent",11=>"allySide",13=>"randomNormal"')]
    }

def run(out,name,args):
    r=subprocess.run([str(x) for x in args],capture_output=True,text=True,encoding='utf-8',timeout=180)
    write_json(out/(name+'-command.json'),{'args':[str(x) for x in args],'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stdout+r.stderr)

def append_match(text,function,rows):
    """Append to one generated match, preserving every original arm verbatim."""
    start=text.index('fn '+function+'(');end=text.index('_=>',start)
    return text[:end]+''.join(rows)+text[end:]

def headers(out,cohort):
    dex=json.loads((out/'dex.json').read_text(encoding='utf-8'));meta=json.loads((out/'diversity-metadata.json').read_text(encoding='utf-8'))
    ids={k:{r['id']:r['numeric_id'] for r in dex[k]} for k in ('species','items','abilities','natures','moves','types')}
    # Only add new labels. Existing arms and their ordering stay byte-exact.
    extra={'species':['salamence','salamencemega'],'items':['salamencite'],
        'abilities':['aerilate'],'moves':['tailwind','highhorsepower'],'natures':['careful']}
    pv=(out/'preview_dex.rs').read_text();bd=(out/'boundary_dex.rs').read_text()
    for number,kind in enumerate(('species','items','abilities','natures','moves')):
        for name in extra[kind]:
            n=ids[kind][name];label=meta['names'][kind][name]
            pv=append_match(pv,'pv_name',[f'({number},{n})=>{json.dumps(label)},\n'])
            pv=append_match(pv,'pv_id',[f'({number},{n})=>{json.dumps(name)},\n'])
            bd=append_match(bd,'bd_label',[f'({number},{n})=>{json.dumps(label)},\n'])
            bd=append_match(bd,'bd_id',[f'({number},{n})=>{json.dumps(name)},\n'])
            bd=append_match(bd,'bd_number',[f'({number},{json.dumps(name)})=>{n},\n'])
    bd=append_match(bd,'bd_entry_species',[f'{json.dumps(meta["names"]["species"]["salamence"])}=>{ids["species"]["salamence"]},\n'])
    (out/'preview_dex.rs').write_text(pv,encoding='utf-8');(out/'boundary_dex.rs').write_text(bd,encoding='utf-8')
    header=(out/'dispatch_dex.rs').read_text()
    header+='\n'+''.join(f'const {constant}:u32={ids[kind][name]};\n' for constant,kind,name in
        [('M_TAILWIND','moves','tailwind'),('A_AERILATE','abilities','aerilate'),('T_NORMAL','types','normal')])
    primitive=json.loads((out/'mechanics-data.json').read_text())
    mh=(out/'mechanics_dex.rs').read_text()
    for m in primitive['moves']:
        if m['id'] not in ('tailwind','highhorsepower'):continue
        values={k:m[k] for k in ('power','physical','ignore_defensive','low_kick','accuracy','always','ignore_evasion','recoil','heal',
            'primary','self_boosts','secondary_chance','secondary_status','secondary_flinch','secondary_boosts')};values['move_type']=m['type']
        mh=append_match(mh,'move_data',[f'{m["numeric_id"]}=>Move{{'+','.join(f'{k}:{str(v).lower()}' for k,v in values.items())+'},\n'])
    targets={'normal':0,'any':2,'self':5,'allAdjacentFoes':6,'allySide':11}
    dispatch=json.loads((out/'dispatch-data.json').read_text())
    for row in meta['moves']:
        if row['id'] not in ('tailwind','highhorsepower'):continue
        dispatch['moves'].append(row);values={k:row[k] for k in ('priority','status','contact','sound','protect','thaws','defrost')};values['target']=targets[row['target']]
        header=append_match(header,'dispatch_move',[f'{row["numeric_id"]}=>DispatchMove{{'+','.join(f'{k}:{str(v).lower()}' for k,v in values.items())+'},\n'])
    header=replace_once(header,'DISPATCH_SETS:[SetInput;12]','DISPATCH_SETS:[SetInput;18]')
    sets=''
    for s in cohort['teams'][2]['runtime']:
        values={k:ids[kind][s[k]] if s[k] else 0 for k,kind in (('species','species'),('item','items'),('ability','abilities'),('nature','natures'))}
        values.update(gender={'':0,'M':1,'F':2,'N':3}[s['gender']],level=s['level'],points=[s['points'][k] for k in ('hp','atk','def','spa','spd','spe')],
            ivs=[s['ivs'][k] for k in ('hp','atk','def','spa','spd','spe')],moves=[ids['moves'][m] for m in s['moves']])
        sets+='SetInput{'+','.join(f'{k}:{v}' for k,v in values.items())+'},\n'
    offset=header.index('];',header.index('const DISPATCH_SETS:'))
    header=header[:offset]+sets+header[offset:]
    (out/'dispatch_dex.rs').write_text(header,encoding='utf-8');(out/'mechanics_dex.rs').write_text(mh,encoding='utf-8');write_json(out/'dispatch-data.json',dispatch)
    battle=(out/'battle_dex.rs').read_text();entry=next(m for m in json.loads((out/'diversity-megas.json').read_text())['mega'] if m['species']=='salamence')
    battle=append_match(battle,'mega_form',[f'({ids["species"][entry["species"]]},{ids["items"][entry["item"]]})=>Some(({ids["species"][entry["form"]]},{ids["abilities"][entry["ability"]]})),\n'])
    (out/'battle_dex.rs').write_text(battle,encoding='utf-8')

def build(out):
    cfg=json.loads((ROOT/'config/selfplay/native_diversity.json').read_text());foundation=ROOT/cfg['foundation']
    if cfg['training_admission'] is not False or cfg['complete_supported_domain_contract'] is not False or file_hash(foundation)!=cfg['foundation_sha256']:raise ValueError('Diagnostic foundation/scope changed')
    base=verify_manifest(foundation)
    if base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']!=0:raise ValueError('Foundation mismatch')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text())
    if recipe['paid_compute_budget'] is not None:raise ValueError('No paid compute authorized')
    engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],Path(base['engine_root']))
    corpus=TrainingCorpus(ROOT/recipe['corpus'],recipe['corpus_sha256'],engine['tree_sha256'])
    cohort=json.loads(Path(base['artifacts']['cohort.json']['path']).read_text())
    team_id=cfg['additional_team_id'];binding=corpus.binding(team_id);runtime=corpus.runtime_team(team_id)
    if binding['split']!='train' or binding['runtime_sha256']!=cfg['additional_runtime_sha256']:raise ValueError('Training-only exact candidate required')
    cohort['teams'].append({**binding,'runtime':runtime});cohort['schema']='diagnostic-diversity-cohort-v1'
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    out.mkdir(parents=True)
    source_hashes={name:file_hash(ROOT/name) for name in SOURCES}
    for name,row in base['artifacts'].items():
        if '/' not in name and (Path(name).suffix=='.rs' or name in ('dex.json','cohort.json','dispatch-data.json')):shutil.copyfile(row['path'],out/name)
    write_json(out/'cohort.json',cohort)
    write_json(out/'candidate-provenance.json',corpus.team(team_id))
    for name,edits in transforms().items():
        text=(out/name).read_text(encoding='utf-8-sig')
        for old,new in edits:text=replace_once(text,old,new)
        (out/name).write_text(text,encoding='utf-8')
    write_json(out/'diversity-source-edits.json',transforms())
    shutil.copyfile(ROOT/'tools/selfplay_general/diversity.rs',out/'diversity.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("diversity.rs");\n')
    run(out,'mechanics-metadata',['node',ROOT/'scripts/selfplay_mechanics_dex.js',base['engine_root'],out/'cohort.json',out/'dex.json',out/'mechanics-data.json'])
    run(out,'diversity-metadata',['node',ROOT/'scripts/selfplay_diversity_metadata.js',base['engine_root'],out/'cohort.json',out/'mechanics-data.json',out/'diversity-metadata.json'])
    run(out,'mega-metadata',['node',ROOT/'scripts/selfplay_battle_metadata.js',base['engine_root'],out/'cohort.json',out/'diversity-megas.json'])
    headers(out,cohort)
    # Old dependency/logging tables and proof artifacts are historical context.
    # They are deliberately unavailable through the new diagnostic pool.
    write_json(out/'diversity-open-gates.json',{'admission':False,'pending':['complete retained-field/future-state closure','Dex/format/rule dependencies',
        'raw logging and bounds','constructor/entry and stochastic interactions','prospective statistical gates','independent review and explicit admission'],
        'historical_proofs_do_not_cover_new_domain':True})
    tc=ROOT/recipe['toolchain'];common=[tc/'bin/rustc.exe',out/'combined.rs','--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld',
        '-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes']
    run(out,'compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',out/'preview.dll'])
    run(out,'test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',out/'native-tests.exe'])
    run(out,'native-test',[out/'native-tests.exe'])
    for name in SOURCES:
        if file_hash(ROOT/name)!=source_hashes[name]:raise ValueError('Source changed during build: '+name)
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    abi_flags=('diagnostic_extension','transport_extension','constructor_extension','payload_extension','forward_extension',
        'queue_extension','dependencies_extension','chance_extension','gen5_extension')
    payload={**{k:base[k] for k in abi_flags},'schema':'native-retention-build-v1','format_id':REGULATION.doubles_format,
        'transition_backend':'native-retention-lifecycle-unadmitted','engine':engine,'engine_root':base['engine_root'],
        'reference_release':base['reference_release'],'compiler_sha256':file_hash(tc/'bin/rustc.exe'),
        'linker_sha256':file_hash(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),
        'diversity_extension':'native-diversity-diagnostic-v1','diversity_foundation':{'path':str(foundation),'sha256':file_hash(foundation)},
        'complete_supported_domain_contract':False,'candidate_teams':3,'native_training_teams_admitted':0,
        'scope':'Three exact training-only teams; diagnostic extension. Inherited proofs only apply to the historical two-team build.',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)})
    verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'candidate_teams':3,'admitted':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.out)
