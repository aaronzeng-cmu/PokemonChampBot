"""Seal lossless archive/replay preparation with zero new comparison/admission credit."""
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import read,bound,source_check,tests
from src.doubles.selfplay.trace_archive import verify_archive,metadata
from src.doubles.selfplay.campaign_preparation import fresh_output
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json,git_inventory

START=ROOT/'tmp/selfplay-p3af-start-01';BUILD=ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json'
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'config/selfplay/trace_archive.json','src/doubles/selfplay/trace_archive.py',
       'scripts/archive_selfplay_campaign.py','scripts/check_selfplay_archive_statistics.py',
       'scripts/benchmark_selfplay_trace_archive.py','tests/selfplay/test_trace_archive.py',
       'scripts/audit_selfplay_trace_archive.py','docs/selfplay/P3AF_LOSSLESS_TRACE_ARCHIVE.md'}

def audit(out):
    out=fresh_output(out)
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {n for n in before if before[n]!=after.get(n)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace edits')
    for row in read(START/'prior-documents.json'):
        p=Path(row['frozen_path'])
        if file_hash(p)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Old handoff suffix changed')
    for row in read(START/'prior-manifests.json'):
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Prior seal changed')
    old_path=ROOT/'tmp/selfplay-p3ae-release-01/run-manifest.json';old=verify_manifest(old_path)
    b=verify_manifest(BUILD);source_check(b)
    history={};rows=old['preservation']['historical_manifests_verified']+[old['preservation']['prior_release'],bound(old_path)]
    rows += [r for r in old['artifacts'].values() if Path(r['path']).name in ('run-manifest.json','build-manifest.json')]
    for row in rows:
        p=Path(row['path']);key=str(p.resolve())
        if file_hash(p)!=row['sha256']:raise ValueError('Historical seal changed')
        if key not in history:history[key]={**bound(p),'manifest_sha256':verify_manifest(p)['manifest_sha256']}
    for row in b['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(p,r) for p,r in (
        (ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),
        (ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR))]
    paths={'archive':ROOT/'tmp/selfplay-p3af-archive-04/run-manifest.json',
        'statistics':ROOT/'tmp/selfplay-p3af-statistics-04/run-manifest.json',
        'measurement':ROOT/'tmp/selfplay-p3af-measurement-02/run-manifest.json',
        'native':ROOT/'tmp/selfplay-p3af-native-02/run-manifest.json'}
    ms={n:verify_manifest(p) for n,p in paths.items()}
    archive=verify_archive(paths['archive']);source_check(ms['archive'])
    if (archive['games'],archive['boundaries'],archive['unique_words'])!=(8,229,4142):raise ValueError('Archive source scope drift')
    if archive['plain_bytes']!=83657579 or archive['compressed_bytes']!=9668844:raise ValueError('Archive trace bytes changed')
    source_runs=[Path(e['source_run']['path']) for e in archive['entries']]
    for row,path in zip(archive['entries'],source_runs,strict=True):
        original=verify_manifest(path);source_check(original)
        if file_hash(path)!=row['source_run']['sha256'] or file_hash(Path(original['artifacts']['reference.jsonl']['path']))!=row['plain_sha256']:
            raise ValueError('Original diagnostic source changed')
    relocated=ROOT/'tmp/selfplay-p3af-relocated-04/run-manifest.json';proof=read(START/'relocation-proof-04.json')
    if proof['external_read_attempts'] or proof['original_alias_reads_allowed'] or proof['verified_games']!=8 or proof['same_manifest_sha256']!=file_hash(paths['archive']):
        raise ValueError('Portable source-independent verification missing')
    verify_archive(relocated,proof['same_manifest_sha256'])
    if file_hash(relocated)!=file_hash(paths['archive']):raise ValueError('Relocation rewrote sealed metadata')
    earlier=[]
    for revision,proof_name in [('01','relocation-proof.json'),('02','relocation-proof-02.json'),('03','relocation-proof-03.json')]:
        prior=ROOT/f'tmp/selfplay-p3af-archive-{revision}/run-manifest.json';prior_archive=verify_archive(prior)
        if file_hash(prior)!=read(START/proof_name)['same_manifest_sha256']:raise ValueError('Earlier source capsule was rewritten')
        if [r['compressed_sha256'] for r in prior_archive['entries']]!=[r['compressed_sha256'] for r in archive['entries']]:
            raise ValueError('Consumer hardening changed encoded trace bodies')
        earlier.append(prior)
    stats=ms['statistics'];baseline=verify_manifest(ROOT/'tmp/selfplay-p3ae-statistics-01/run-manifest.json')
    if not stats['exact_sample_and_verdict_parity'] or not stats['all_original_game_records_consumed'] or stats['ordinary_family_pass'] or stats['new_comparison_games']:
        raise ValueError('Archive statistical replay misclassified')
    for name in ('samples.json','statistics.json'):
        if read(Path(stats['artifacts'][name]['path']))!=read(Path(baseline['artifacts'][name]['path'])):raise ValueError('Statistical parity changed')
    source_check(stats)
    native=ms['native'];old_native=verify_manifest(ROOT/'tmp/selfplay-p3ae-benchmark-02/run-manifest.json')
    source_check(native)
    if not native['native_sequence_parity'] or native['games_per_repetition']!=8 or native['boundaries_per_repetition']!=229 or native['new_comparison_games']:
        raise ValueError('Native archive replay misclassified')
    hashes={r['sequence_sha256'] for r in native['results']}
    if len(native['results'])!=3 or len(hashes)!=1 or hashes!={r['sequence_sha256'] for r in old_native['results']}:raise ValueError('Native archive sequence differs')
    measured=ms['measurement']
    if measured['archive']['sha256']!=file_hash(paths['archive']) or len(measured['results'])!=3 or measured['warmup_repetitions']!=1:
        raise ValueError('Archive IO measurement incomplete')
    counts=[tests(START/'selfplay-tests-01.xml'),tests(START/'adjacent-tests-01.xml')]
    later=tests(START/'native-pin-tests-03.xml')
    if counts!=[1600,83] or tests(START/'targeted-tests-01.xml')!=44 or later!=4:raise ValueError('Final Python checks incomplete')
    for name,n in [('rust_current',90),('rust_dispatch',10),('rust_fast',2)]:
        row=read(START/(name+'-command.json'))
        if row['exit_code'] or f'{n} passed' not in row['stdout']:raise ValueError('Rust tests failed')
    for name in ('archive-final-04','verify-final-04','statistics-final-04','measure-final','native-final','selfplay_tests','adjacent_tests','rust_current','rust_dispatch','rust_fast','p2-replay'):
        if read(START/(name+'-command.json'))['exit_code']:raise ValueError('Final command failed: '+name)
    failed=read(START/'native-command.json')
    failed_input=ROOT/'tmp/selfplay-p3af-native-01/archived-input/run-manifest.json'
    if failed['exit_code']!=1 or "KeyError: 'reference_archive.json'" not in failed['stderr']:
        raise ValueError('Original failed native attempt was lost or reclassified')
    if 'reference_archive.json' in verify_manifest(failed_input)['artifacts']:
        raise ValueError('Failed benchmark input was rewritten')
    reject=read(START/'admission-reject-final-04-command.json')
    if reject['exit_code']!=1 or 'never authorizes admission' not in reject['stderr']:raise ValueError('Admission guard missing')
    replay=json.loads(read(START/'p2-replay-command.json')['stdout'])
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay failed')
    for m in ms.values():
        if any(m.get(k,0) for k in ('admission_campaign_allowed','complete_supported_domain_contract','new_comparison_games','post_review_sample_credit','native_training_teams_admitted','admission_games','admission_boundaries')):
            raise ValueError('Archive promoted diagnostic evidence')
    out.mkdir();preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,
        'added':sorted(ADDED),'modified':sorted(MODIFIED),'prior_release':bound(old_path),
        'historical_manifests_verified':list(history.values()),'engines':engines,
        'p2_runtime_files_preserved':len(b['reference_release']['runtime']),'original_trace_bytes_preserved':archive['plain_bytes']}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[old_path,BUILD,*paths.values(),*source_runs,*earlier,relocated,failed_input,
              ROOT/'tmp/selfplay-p3ae-statistics-01/run-manifest.json',ROOT/'tmp/selfplay-p3ae-benchmark-02/run-manifest.json']
    external += [p for p in START.rglob('*') if p.is_file() and not any(part.startswith('pytest-') for part in p.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3af-*.py'))
    payload={'schema':'lossless-diagnostic-trace-archive-release-v1','historical_games_replayed':8,'historical_boundaries':229,'historical_actual_words':4142,
        'new_comparison_games':0,'plain_trace_bytes':archive['plain_bytes'],'compressed_trace_bytes':archive['compressed_bytes'],
        'compressed_fraction':archive['compressed_fraction'],'source_independent_relocation_verified':True,
        'statistical_sample_and_verdict_parity':True,'native_sequence_parity':True,
        'python_tests':sum(counts)+later,'full_selfplay_tests':counts[0],'supplemental_native_pin_tests':later,
        'adjacent_tests':counts[1],'new_targeted_tests':48,'rust_test_executions':102,'distinct_declared_rust_tests':94,
        'preserved_failed_native_preflight_attempts':1,
        'median_decoded_mib_per_second':measured['median_decoded_mib_per_second'],
        'median_native_diagnostic_games_per_second':native['median_diagnostic_games_per_second'],
        'review_status':'pending_independent_review','rare_gate_accepted':False,'admission_campaign_allowed':False,
        'complete_supported_domain_contract':False,'prior_families_pooled':False,'post_review_sample_credit':0,
        'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,
        'strength':'unmeasured','p2_replay':replay,'preservation':preservation,
        'remaining':['Independent source/R3/rare-gate review and ordinary-null interpretation remain pending; user explicitly requested continued preparation',
            'Separate accepted contract before fresh frozen admission; archived/replayed historical diagnostics earn zero credit',
            'At least 1000 full games and 100000 boundaries with all required source/mechanic/statistical/actor/journal/snapshot gates and zero unexplained exits',
            'Future compressed-output producer/runner integration needs its own frozen contract; old sources are retained, not retired by this archive utility',
            'Collection throughput, certified diversity and policy training after admission'],
        'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);audit(p.parse_args().out)
