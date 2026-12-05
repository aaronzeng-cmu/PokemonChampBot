"""Stream immutable original traces into a separately reviewed archival verdict.

The original campaign is never executed, assessed in place, or resealed. Only
the reviewed application annotation is derived; all other input bytes stay put.
"""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import hashlib
import json
import os
import shutil
import time

from . import archival_contract as contract
from . import campaign_execution as execution
from .admission_campaign import decision
from .campaign_preparation import binding, fresh_output, seal
from .campaign_statistics import sample, evaluate
from .closed_driver import strict_json
from .engine_validation import verify_engine_manifest
from .provenance import canonical_bytes, digest, file_hash, write_json

ROOT = contract.ROOT
TAGS = frozenset(('move','switch','drag','replace','upkeep','turn','win','tie'))
# Same complete boundary fields required by the original campaign validator.
FIELDS = ('gen5_boundaries','gen5_restored_boundaries','chance_boundaries','future_boundaries',
    'ordered_chance_boundaries','raw_snapshot_states','snapshots','logging_boundaries',
    'dependencies_boundaries','queue_boundaries','forward_boundaries','payload_boundaries',
    'constructor_boundaries','transport_boundaries','control_boundaries','omission_boundaries',
    'retention_boundaries','callback_boundaries','callback_draw_boundaries')


def require(ok, message):
    contract.require(ok, message)


def application_window(log, start, raw_end):
    """Exact port of the independently accepted applicationWindow JS function."""
    require(type(log) is list and type(start) is int and type(raw_end) is int
            and 0 <= start <= raw_end <= len(log), 'Applied observer log bounds')
    end, stop = raw_end, None
    for i in range(start, raw_end):
        require(type(log[i]) is str, 'Applied observer protocol line')
        fields = log[i].split('|', 2)
        tag = fields[1] if len(fields) > 1 else None
        if tag in TAGS:
            end, stop = i, tag
            break
    return {'lines':log[start:end], 'raw_lines':log[start:raw_end],
            'scope':{'schema':'action-delimited-application-v1','start':start,
                     'end':end,'raw_end':raw_end,'stop':stop}}


def validate_comparisons(m, rows, build, original_sources):
    n, g = m['projected_boundaries'], len(rows)
    require(type(n) is int and 0 < n <= sum(r['cap'] for r in rows), 'Invalid original boundary count')
    require(m['schema'] == 'native-continuous-gen5-run-v1' and m['build'] == build,
            'Wrong original native comparator/build')
    for name in ('errors','legal_prefixes','native_training_teams_admitted','admission_games','admission_boundaries'):
        require(type(m[name]) is int and m[name] == 0, 'Unclean original comparison: '+name)
    for name in ('complete_diagnostic_games','gen5_previews','gen5_entries','chance_previews','chance_entries',
                 'dependencies_previews','dependencies_entries','logging_previews','logging_entries',
                 'queue_previews','queue_entries','forward_previews','forward_entries',
                 'payload_previews','payload_entries','constructor_previews','constructor_entries',
                 'transport_previews','transport_entries','control_entries','omission_entries',
                 'retention_entries','callback_entries','future_entries','flinch_entry'):
        require(type(m[name]) is int and m[name] == g, 'Missing original entry/preview comparison: '+name)
    for name in (*FIELDS, 'flinch_boundary','flinch_restored_boundaries'):
        require(type(m[name]) is int and m[name] == n, 'Missing original full boundary comparison: '+name)
    for name in ('full_actor_sides','full_dto_sides','snapshot_actor_sides'):
        require(type(m[name]) is int and m[name] == 2*n, 'Missing original actor comparison: '+name)
    for name in ('entry_actor_sides','preview_actor_sides'):
        require(type(m[name]) is int and m[name] == 2*g, 'Missing original actor entry: '+name)
    for name in ('journal_sides','boundary_component_sides'):
        require(type(m[name]) is int and m[name] == 2*(n+g), 'Missing original journal/components: '+name)
    for name, value in m.items():
        if name.endswith(('_rejections','_witness_mutations')) or name == 'witness_mutations':
            require(type(value) is int and value == 0, 'Original rejection/witness retained: '+name)
    require(len(m['per_game_sequence_sha256']) == g
            and digest(m['per_game_sequence_sha256']) == m['native_sequence_sha256'], 'Original native sequence seal changed')
    contract.capsule(m, original_sources, deep=False)


def result_members(path, m):
    """Original result trees are immutable, including newly added files."""
    expected = set(m['artifacts']) | {'run-manifest.json'}
    actual = {p.relative_to(path.parent).as_posix() for p in path.parent.rglob('*') if p.is_file()}
    require(actual == expected, 'Original result file membership changed')
    for name, row in m['artifacts'].items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts
                and Path(row['path']).resolve() == (path.parent/relative).resolve(), 'Original artifact path substituted')


def strict_line(line):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, 'Duplicate reference JSON key: '+key)
            value[key] = item
        return value
    def invalid(value):
        raise ValueError('Nonfinite reference value: '+value)
    return json.loads(line, object_pairs_hook=pairs, parse_constant=invalid)


def canonical_game_digest(value):
    """Use the bound C JSON encoder, buffering only this one game's encoding.

    The bounded benchmark compares exact hashes to the prior streaming encoder.
    No full reference or second decoded game is retained. Peak memory is measured
    before selecting a worker allocation for the separately accepted full run.
    """
    return digest(value)


def reference_games(path, expected, maximum):
    """Verify exact bytes at EOF; no partial output can become a verdict."""
    sha = hashlib.sha256()
    with path.open('rb') as reader:
        while True:
            line = reader.readline(maximum + 1)
            if not line:
                break
            require(len(line) <= maximum and line.endswith(b'\n'), 'Oversized/torn original game')
            sha.update(line)
            yield strict_line(line), hashlib.sha256(line).hexdigest()
    require(sha.hexdigest() == expected, 'Original reference bytes changed')


def transform_game(game, receipt_writer):
    """Only replace application annotations; receipt hashes retain their lineage."""
    require(game['complete'] is True, 'Incomplete archived game')
    require(game['initial']['mechanics'] == [], 'Unexpected pre-boundary original mechanics')
    windows = cropped = 0
    chain = hashlib.sha256()
    for boundary, frame in enumerate(game['boundaries']):
        log = frame['log']
        offset = len(frame['logging']['state']['lines']) - len(log)
        require(offset >= 0, 'Original log prefix length changed')
        events = frame['mechanics']
        for i, event in enumerate(events):
            app = event['application']
            require(set(app) == {'before','lines'} and app['before']['word'] == event['word'],
                    'Original application schema/word changed')
            following = next((other for other in events[i+1:] if other['channel'] == 7), None)
            raw_end = following['log_position'] if following else offset + len(log)
            begin = event['log_position']
            require(type(begin) is int and type(raw_end) is int and offset <= begin <= raw_end <= offset+len(log),
                    'Original application position changed')
            require(app['lines'] == log[begin-offset:raw_end-offset], 'Original raw window/log disagreement')
            derived = application_window(log, begin-offset, raw_end-offset)
            for key in ('start','end','raw_end'):
                derived['scope'][key] += offset
            derived = {'before':app['before'], **derived}
            receipt = {'game':game['id'],'boundary':boundary,'ordinal':event['ordinal'],'word':event['word'],
                'original_application_sha256':digest(app),'derived_application_sha256':digest(derived),
                'scope':derived['scope']}
            encoded = canonical_bytes(receipt) + b'\n'
            receipt_writer.write(encoded);chain.update(encoded)
            event['application'] = derived
            windows += 1
            cropped += derived['scope']['end'] < raw_end
    return {'windows':windows,'cropped':cropped,'receipt_sha256':chain.hexdigest()}


def _process_shard(m, entry, out):
    """Deeply validate one entire original shard; never call a simulator."""
    out = Path(out)
    out.mkdir()
    begin = time.perf_counter()
    result_path = contract.checked(entry['result'])
    result = contract.manifest(result_path, skip=('reference.jsonl',))
    result_members(result_path, result)
    rows = strict_json(contract.checked(entry['schedule']))['games']
    require(strict_json(Path(result['artifacts']['schedule.json']['path']))['games'] == rows
            and [r['id'] for r in rows] == entry['ids'], 'Substituted original shard schedule')
    validate_comparisons(result, rows, m['original_build'], m['original_sources'])
    require(result['artifacts']['reference.jsonl'] == entry['reference'], 'Original reference substituted')
    head = contract.manifest(contract.checked(entry['header']))
    attempt = result_path.parent.parent
    command = execution.read_command(attempt,head,{'schedule':entry['schedule']},
                                     {'details':{'invocation':entry['invocation']}})
    require(binding(attempt/'command.json') == entry['command']
            and type(command['exit_code']) is int and command['exit_code'] == 0
            and command.get('launch_error') is None, 'Original durable exit is not clean zero')
    oracle = strict_json(Path(result['artifacts']['reference-command.json']['path']))
    require(type(oracle['exit_code']) is int and oracle['exit_code'] == 0
            and oracle['stderr'] == '' and strict_json(result_path.parent/'errors.json') == [],
            'Original reference/native error retained')
    original_build_path = ROOT/m['original_basis_inputs']['oracle_build']['path']
    original_build = strict_json(original_build_path)
    expected_args = ['node', str(ROOT/'scripts/selfplay_campaign_oracle.js'), original_build['engine_root'],
        original_build['artifacts']['cohort.json']['path'],original_build['artifacts']['dex.json']['path'],
        str(result_path.parent/'schedule.json'),str(result_path.parent/'reference.jsonl'),
        original_build['history_certificate']['path'],str(original_build_path)]
    require(oracle['args'] == expected_args, 'Original oracle command/input binding changed')
    metadata_seconds = time.perf_counter()-begin
    samples, games, windows, cropped, boundaries = [], [], 0, 0, 0
    receipt_path = out/'annotations.jsonl'
    parse_seconds = transform_seconds = sample_seconds = derivative_hash_seconds = 0.0
    import psutil
    process = psutil.Process()
    sampled_rss = process.memory_info().rss
    with receipt_path.open('xb') as writer:
        iterator = reference_games(Path(entry['reference']['path']), entry['reference']['sha256'],m['policy']['maximum_game_bytes'])
        for row in rows:
            before = time.perf_counter()
            try:
                game, line_sha = next(iterator)
            except StopIteration as exc:
                raise ValueError('Missing archived game') from exc
            parse_seconds += time.perf_counter()-before
            sampled_rss = max(sampled_rss, process.memory_info().rss)
            require(game['id'] == row['id'] and game['complete'] is True, 'Archived game identity/completion changed')
            before = time.perf_counter();note = transform_game(game, writer)
            transform_seconds += time.perf_counter()-before
            before = time.perf_counter();selected = sample(game)
            sample_seconds += time.perf_counter()-before
            before = time.perf_counter();derived_sha = canonical_game_digest(game)
            derivative_hash_seconds += time.perf_counter()-before
            samples.append(selected)
            games.append({'id':game['id'],'original_line_sha256':line_sha, **note,
                'derived_canonical_game_sha256':derived_sha,
                'derivative_recipe_sha256':digest({'original_line_sha256':line_sha,
                    'annotation_receipts_sha256':note['receipt_sha256'],'transform':m['policy']['transform']}),
                'sample_sha256':digest(selected)})
            windows += note['windows'];cropped += note['cropped'];boundaries += len(game['boundaries'])
            del game  # Release the complete graph before decoding the next game.
        try:
            next(iterator)
        except StopIteration:
            pass  # Also completes the streaming byte-hash verification.
        else:
            raise ValueError('Extra archived game')
    require(boundaries == result['projected_boundaries'] == entry['recorded_boundaries'], 'Archived boundary count mismatch')
    require(sum(s['boundaries'] for s in samples) == boundaries
            and sum(s['unique_words'] for s in samples) == result['unique_post_entry_words'],
            'Archived sampled boundary/word count mismatch')
    contract.checked(entry['result']);contract.checked(entry['command'])
    write_json(out/'samples.json',samples);write_json(out/'games.json',games)
    record = {'index':entry['index'],'original_result':entry['result'],'original_reference':entry['reference'],
        'historical_execution_reused':True,'new_battle_games':0,'games':len(games),'boundaries':boundaries,
        'windows':windows,'windows_cropped':cropped,'all_original_artifacts_verified':True,
        'reference_byte_hash_verified':True,'metadata_seconds':metadata_seconds,
        'parse_hash_seconds':parse_seconds,'transform_receipt_seconds':transform_seconds,'sample_seconds':sample_seconds,
        'derivative_hash_seconds':derivative_hash_seconds,
        'total_seconds':time.perf_counter()-begin,'receipt_bytes':receipt_path.stat().st_size,
        'maximum_sampled_rss_bytes':sampled_rss,
        'peak_working_set_bytes':getattr(process.memory_info(),'peak_wset',None),
        'original_reference_bytes':Path(entry['reference']['path']).stat().st_size,
        'samples':binding(out/'samples.json'),'game_lineage':binding(out/'games.json'),'receipts':binding(receipt_path)}
    write_json(out/'verified-shard.json',record)
    return record


def process_shard(m, entry, out):
    out = Path(out)
    require(not out.exists(), 'Archived shard output already started; preserve it')
    try:
        return _process_shard(m,entry,out)
    except BaseException as exc:
        if out.exists():
            execution.write_once(out/'failure.json',{'index':entry['index'],'type':type(exc).__name__,
                'message':str(exc),'original_result':entry['result'],'partial_result_promotable':False})
        raise


def run_shards(m, entries, out, workers):
    require(type(workers) is int and workers in m['policy']['benchmark_workers'], 'Unreviewed worker count')
    pool = ProcessPoolExecutor(max_workers=workers)
    pending, results = {}, {}
    rows = iter(entries)
    try:
        while True:
            while len(pending) < workers:
                try:entry = next(rows)
                except StopIteration:break
                future = pool.submit(process_shard,m,entry,out/f"shard-{entry['index']:04d}")
                pending[future] = entry['index']
            if not pending:break
            done, _ = wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                results[index] = future.result()
                with (out/'execution-events.jsonl').open('ab') as log:
                    log.write(canonical_bytes({'index':index,'outcome':'verified','at_unix_ns':time.time_ns()})+b'\n')
                print(json.dumps({'shard':index,'outcome':'verified'}),flush=True)
    finally:
        for future in pending:future.cancel()
        pool.shutdown(wait=True,cancel_futures=True)
    return [results[e['index']] for e in entries]


def engine_guard(m):
    b = contract.manifest(contract.checked(m['original_build']))
    require(file_hash(Path(b['engine']['manifest_path'])) == b['engine']['manifest_sha256'], 'Original engine manifest changed')
    return verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))


def benchmark(path, out):
    """A fixed four-shard diagnostic, never the full corrected family."""
    out = fresh_output(out);start = time.perf_counter()
    m, catalog, _ = contract.read_contract(path)
    guard = engine_guard(m)
    out.mkdir();header_seconds = time.perf_counter()-start
    import psutil
    resources = {'disk_free_bytes':shutil.disk_usage(ROOT).free,'available_ram_bytes':psutil.virtual_memory().available,
                 'logical_cpus':psutil.cpu_count(),'sampled_at_unix_ns':time.time_ns()}
    require(resources['disk_free_bytes'] >= m['policy']['minimum_free_bytes'], 'Archival free-disk reserve')
    entries = [catalog[i] for i in m['policy']['benchmark_indices']]
    cases = []
    for workers in m['policy']['benchmark_workers']:
        available = psutil.virtual_memory().available
        peak = max((r['peak_working_set_bytes'] or r['maximum_sampled_rss_bytes']
                    for case in cases for r in case['shards']),default=2**29)
        require(available >= workers*peak + 2**30, 'Insufficient available RAM for bounded workers')
        case = out/f'workers-{workers}';case.mkdir();begin = time.perf_counter()
        records = run_shards(m,entries,case,workers)
        wall = time.perf_counter()-begin
        samples = [s for r in records for s in strict_json(Path(r['samples']['path']))]
        stat_start = time.perf_counter();statistics = evaluate(samples);stat_seconds = time.perf_counter()-stat_start
        write_json(case/'statistics.json',statistics)
        cases.append({'workers':workers,'seconds':wall,'statistics_seconds':stat_seconds,
            'available_ram_before_bytes':available,
            'samples_sha256':digest(samples),'statistics_sha256':digest(statistics),'shards':records})
    require(len({c['samples_sha256'] for c in cases}) == len({c['statistics_sha256'] for c in cases}) == 1,
            'Concurrency changed deterministic samples/statistics')
    contract.read_contract(path)
    return seal(out,{'schema':'archival-reassessment-bounded-benchmark-v1','contract':binding(path),
        'indices':m['policy']['benchmark_indices'],'distinct_historical_games':64,
        'repeated_execution_is_benchmark_only':True,'cases':cases,'header_seconds':header_seconds,
        'cache_order':m['policy']['benchmark_workers'],'cold_cache_controlled':False,
        'engine_guard':guard,'resources':resources,'full_reassessment_started':False,
        'full_family_outcomes_viewed':False,'historical_admission_credit':0,'training_admitted':False,'strength':'unmeasured'})


def assess(path, out, acceptance_path, workers=1):
    """Only an exact separately accepted contract may assess all original rows."""
    out = fresh_output(out)
    m, catalog, schedule = contract.read_contract(path)
    approval = contract.acceptance(acceptance_path,path,m)  # Before output/reference parse.
    require(out == Path(approval['assessment_output']).resolve() and workers == approval['workers'],
            'Assessment output/workers differ from the single accepted attempt')
    engine = engine_guard(m)
    require(shutil.disk_usage(ROOT).free >= m['policy']['minimum_free_bytes'], 'Archival free-disk reserve')
    out.mkdir()
    with execution.writer_lock(out):
        execution.write_once(out/'invocation.json',{'contract':binding(path),'acceptance':binding(acceptance_path),
            'workers':workers,'started_at_unix_ns':time.time_ns(),'new_battle_execution_allowed':False})
        try:
            records = run_shards(m,catalog,out,workers)
            require(len(records) == m['expected_shards'], 'Incomplete archival execution')
            samples = [s for r in records for s in strict_json(Path(r['samples']['path']))]
            order = {r['id']:i for i,r in enumerate(schedule['games'])}
            require(len(samples) == len(order) == m['expected_games']
                    and {s['id'] for s in samples} == set(order), 'Incomplete/duplicate archival samples')
            samples.sort(key=lambda s:order[s['id']]);statistics = evaluate(samples)
            total = sum(r['boundaries'] for r in records)
            require(total == statistics['boundaries'] == m['recorded_boundaries'], 'Archival/full-comparison totals differ')
            status = {'all_shards_complete':True,'clean_execution':True,'ordered_single_attempts':True,
                      'diagnostic_games':len(samples),'diagnostic_boundaries':total}
            verdict = decision(m['requirements'],[status],statistics)
            contract.read_contract(path);contract.acceptance(acceptance_path,path,m)
            write_json(out/'samples.json',samples);write_json(out/'statistics.json',statistics)
            write_json(out/'verified-shards.json',records)
            # Keep the coordination byte out of the seal while its OS lock is held.
        except BaseException as exc:
            execution.write_once(out/'failure.json',{'type':type(exc).__name__,'message':str(exc),
                'partial_result_promotable':False,'retry_or_replacement_allowed':False})
            raise
    return seal(out,{'schema':'separate-archival-validation-verdict-v1','contract':binding(path),
        'acceptance':binding(acceptance_path),'validation_pass':verdict['campaign_pass'],
        'failure_reasons':verdict['failure_reasons'],'historical_execution_games':len(samples),
        'archival_validation_boundaries':total,'new_battle_games':0,'engine_guard':engine,
        'original_failed_verdict_preserved':True,'existing_proof_obligations_bound':True,
        'all_original_artifacts_verified':True,'all_corrected_application_checks_complete':True,
        'complete_admission_certificate':False,'training_admitted':False,
        'native_training_teams_admitted':0,'strength':'unmeasured'})
