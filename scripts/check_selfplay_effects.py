"""Closed-entry full Gen5 comparisons plus original applied-effect observations."""
from __future__ import annotations
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.closed_driver import preflight,specification

SOURCES=('scripts/check_selfplay_effects.py','scripts/selfplay_effects_oracle.js','scripts/selfplay_effects_state.js','scripts/selfplay_closed_driver.js','src/doubles/selfplay/closed_driver.py','config/selfplay/closed_driver.json','config/selfplay/effects_statistics.json','scripts/selfplay_stochastic_oracle.js','scripts/selfplay_stochastic_state.js')
def check(out,build_path,schedule_path,reference_run=None):
    # Must precede output creation, comparison-module/native import and subprocess execution.
    schedule,build=preflight(build_path,schedule_path)
    reference=None
    if reference_run is not None:
        from scripts.audit_selfplay_admission import verify_manifest
        from src.doubles.selfplay.provenance import file_hash,write_json
        prior_path=reference_run.resolve()
        if not prior_path.is_relative_to(ROOT/'tmp') or file_hash(prior_path) not in specification().get('reference_replay_sha256',[]):raise ValueError('Exact closed sealed-reference binding required')
        prior=verify_manifest(prior_path);previous_build=verify_manifest(Path(prior['build']['path']))
        if prior['schema']!='native-continuous-gen5-run-v1' or prior['native_training_teams_admitted'] or build.get('parting_cap_repair',{}).get('sha256')!=file_hash(Path(prior['build']['path'])):raise ValueError('Exact original foundation reference required')
        for key in ('engine_root','format_id','history_certificate'):
            if build[key]!=previous_build[key]:raise ValueError('Original reference metadata changed: '+key)
        names={k for k in previous_build['artifacts'] if k.endswith('-domain.json')}|{'cohort.json','dex.json','dispatch-data.json'}
        if any(build['artifacts'][k]['sha256']!=previous_build['artifacts'][k]['sha256'] for k in names):raise ValueError('Original reference data changed')
        rows=schedule['games'];old_rows=json.loads(Path(prior['artifacts']['schedule.json']['path']).read_text())['games']
        if rows!=old_rows or prior['gen5_previews']!=len(rows):raise ValueError('Reference rows changed')
        revised={'source/scripts/check_selfplay_effects.py','source/config/selfplay/closed_driver.json'};differences=[]
        for name,row in prior['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:
                if name not in revised:raise ValueError('Original reference source changed: '+name)
                differences.append({'path':name,'prior_sha256':row['sha256'],'current_sha256':file_hash(ROOT/name.removeprefix('source/'))})
        command=Path(prior['artifacts']['reference-command.json']['path']);record=json.loads(command.read_text())
        if record['exit_code']:raise ValueError('Original source generation failed')
        reference=(prior_path,prior,Path(prior['artifacts']['reference.jsonl']['path']),command,differences)
    path=ROOT/'scripts/check_selfplay_gen5.py';source=path.read_text(encoding='utf-8');old="ROOT/'scripts/selfplay_gen5_oracle.js'"
    if source.count(old)!=1:raise ValueError('Gen5 checker source drift')
    scope={'__file__':str(path),'__name__':'applied_effect_comparison_adapter'}
    exec(compile(source.replace(old,"ROOT/'scripts/selfplay_effects_oracle.js'"),str(path),'exec'),scope)
    scope['SOURCES']+=SOURCES
    if reference is not None:
        def reuse(folder,build,schedule,result,certificate,current_build):
            # All input validation above precedes native imports and output creation.
            prior_path,prior,original,command,differences=reference
            shutil.copyfile(original,result);shutil.copyfile(command,folder/'reference-command.json')
            write_json(folder/'reference-reuse.json',{'path':str(prior_path),'sha256':file_hash(prior_path),'original_reference':{'path':str(original),'sha256':file_hash(original)},'original_native_errors_retained':prior['errors'],'source_generation_rerun':False,'every_native_comparison_rerun':True,'revised_facade_sources':differences})
            return scope['references'](result)
        scope['run_oracle']=reuse
    return scope['check'](out,build_path,schedule_path=schedule_path)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);p.add_argument('--reference-run',type=Path);a=p.parse_args();check(a.out,a.build,a.schedule,a.reference_run)
