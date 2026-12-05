"""One complete two-arm integration diagnostic, without final learned scores."""
from pathlib import Path
import time
from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .campaign_preparation import binding, fresh_output, seal
from .competence_protocol import load, CompetencePool, execution_counts
from .competence_learning import initialize, warm, session_contract, audit_warm, audit_round
from .competence_supervision import checked_labels
from .competence_campaign import recover_child, fixed_law_ablations
from .diverse_design import contexts, runtime_fingerprint
from .experiment_storage import GameWriter, checked_index, read_batch
from .provenance import write_json, digest
from .restricted_capability import require
from .session_checkpoint import source_guard
from .tactical_campaign import evaluation, audit_evaluation, check_recovery
from .tactical_learning import rollout
from .tactical_supervision import pack_labels
from .tactical_preflight import uniform_game, corrected_learner_controls
from .tactical_diagnostic import learned_control, audit_learned_control, tactical_suite, suite_metrics, audit_information
from .tactical_corrections import audit_corrections, CONTRACT
from .tactical_teacher import TacticalTeacher
from .three_team_pilot_audit import exact_manifest, normal_exit


def execute(proposal, sha, out):
    m, parent, result, corpora = load(proposal, sha)
    require(runtime_fingerprint(m['design']) == m['runtime'], 'Competence diagnostic runtime drift')
    out = fresh_output(Path(out)); out.mkdir(); deadline = time.perf_counter()+m['design']['diagnostic_wall_seconds']
    labels = checked_labels(archive.checked(m['dataset']), m); samples = pack_labels(labels, m['learner']['model'])
    dex = archive.strict_json(archive.checked(m['dex'])); suite = tactical_suite(labels, TacticalTeacher(dex))
    write_json(out/'tactical-suite.json', suite)
    from .diverse_diagnostic import information_controls
    information_controls(out/'information', m, proposal, corpora)
    models, _, _ = initialize(m, parent, result, m['design']['training_seeds'][0])
    learned_control(out/'initial-control', m, proposal, corpora, models, m['design']['training_seeds'][0], 'initial', deadline, count=128)
    counts = {k: 0 for k in execution_counts(m, diagnostic=True)}; counts['initial_reference_controls'] = 256
    ids = m['pool']['selected']['final']; rows = contexts(2026110113, 'p3bt-uniform-final-legality', ids, 64)
    writer = GameWriter(out/'fresh-final-legality', rows, 'uniform-diagnostic-v1')
    with CompetencePool(m, binding(Path(proposal)), corpora, purpose='final') as pool:
        for row in rows:
            game = uniform_game(pool, row, ids, deadline); audit_corrections(m, 'final', [row], [game])
            writer.append([row], [game]); counts['fresh_final_legality_games'] += 1
    writer.finish(); schedule = archive.strict_json(archive.checked(m['schedule'])); outcomes = []; cases = []; controls = 0
    for seed in m['design']['training_seeds']:
        folder = out/str(seed); folder.mkdir(); models, _, _ = initialize(m, parent, result, seed)
        ev = schedule[str(seed)]['development']
        with CompetencePool(m, binding(Path(proposal)), corpora, purpose='development') as pool:
            part = evaluation(folder/'parent', pool, models, ev, m, seed, 'parent', 'development', deadline)
            outcomes += part; counts['evaluation_games'] += len(part)
        for arm in m['design']['arms']:
            case = folder/arm; case.mkdir(); models, optimizer, steps = initialize(m, parent, result, seed)
            before = suite_metrics(models, suite, m['learner']['model'])
            if arm == 'candidate':
                warm(case/'warm', m, proposal, seed, models, optimizer, samples, diagnostic=True)
                with CompetencePool(m, binding(Path(proposal)), corpora, purpose='development') as pool:
                    part = evaluation(folder/'warm-only', pool, models, ev, m, seed, 'warm-only', 'development', deadline)
                    outcomes += part; counts['evaluation_games'] += len(part)
            write_json(case/'suite-metrics.json', {'before': before, 'after': suite_metrics(models, suite, m['learner']['model'])})
            gae = corrected_learner_controls(m, labels, models); controls += len(gae); write_json(case/'corrected-learner-gae.json', gae)
            ct = session_contract(m, proposal, seed, arm, case, models, diagnostic=True)
            cursor = {'games': 0, 'steps': steps}; checkpoint.save(case/'initial', models, optimizer, None, ct, cursor)
            with CompetencePool(m, binding(Path(proposal)), corpora) as pool:
                for i in range(2):
                    rows = schedule[str(seed)][arm][i*64:(i+1)*64]
                    r = rollout(case/f'round-{i}', pool, models, optimizer, rows, m, ct, cursor, deadline, pause=i == 1)
                    cursor = r['cursor']; counts['validation_training_games'] += 64
                    if i == 1:
                        check_recovery(recover_child(proposal, sha, None, None, out, case/'round-1/live', diagnostic=True), r)
                        counts['recovery_replays'] += 64
            with CompetencePool(m, binding(Path(proposal)), corpora, purpose='development') as pool:
                part = evaluation(case/'evaluation', pool, models, ev, m, seed, arm, 'development', deadline)
                outcomes += part; counts['evaluation_games'] += len(part)
            learned_control(case/'learned-control', m, proposal, corpora, models, seed, arm, deadline, count=8)
            counts['learned_reference_controls'] += 16
            cases.append({'seed': seed, 'arm': arm, 'validation_games': 128, 'ppo_steps': cursor['steps']-304,
                          'supervised_steps': 512 if arm == 'candidate' else 0})
            write_json(out/'progress.json', {'cases': cases, 'counts': counts})
    counts['fixed_law_ablations'] = fixed_law_ablations(out/'fixed-law-ablations', m, proposal, corpora, parent, result, deadline)
    require(counts == execution_counts(m, diagnostic=True) and controls == 24, 'Complete competence diagnostic floors')
    write_json(out/'outcomes.json', outcomes); source_guard(m)
    return seal(out, {'schema': 'competence-integration-diagnostic-v1', 'passed': True,
        'proposal': binding(Path(proposal)), 'counts': counts, 'cases': cases, 'primary_training_credit': 0,
        'fresh_final_learned_scores_inspected': False, 'corrected_learner_gae_controls': controls,
        'request_correction_contract_sha256': digest(CONTRACT), 'new_admissions': 0, 'long_campaign_launched': False})


def audit(proposal, sha, result_path, out):
    m, parent, historical, corpora = load(proposal, sha); d = exact_manifest(result_path); root = Path(result_path).parent
    require(d['schema'] == 'competence-integration-diagnostic-v1' and d['passed'] is True
            and d['proposal'] == binding(Path(proposal)) and d['primary_training_credit'] == 0
            and d['fresh_final_learned_scores_inspected'] is False, 'Wrong competence diagnostic')
    labels = checked_labels(archive.checked(m['dataset']), m); samples = pack_labels(labels, m['learner']['model'])
    schedule = archive.strict_json(archive.checked(m['schedule'])); dex = archive.strict_json(archive.checked(m['dex']))
    suite = tactical_suite(labels, TacticalTeacher(dex)); require(suite == archive.strict_json(root/'tactical-suite.json'), 'Tactical suite drift')
    information = audit_information(root/'information'); models, _, _ = initialize(m, parent, historical, m['design']['training_seeds'][0])
    counts = {k: 0 for k in execution_counts(m, diagnostic=True)}
    counts['initial_reference_controls'] = audit_learned_control(root/'initial-control', m, models,
        m['design']['training_seeds'][0], 'initial', count=128)
    rows = contexts(2026110113, 'p3bt-uniform-final-legality', m['pool']['selected']['final'], 64)
    index = checked_index(root/'fresh-final-legality', rows)
    from .three_team_pilot_audit import validate_stream
    for row, record in zip(rows, index, strict=True):
        games = read_batch(root/'fresh-final-legality', [row], [record])
        for side in (0, 1): validate_stream(games[0], side, 'uniform-diagnostic-v1')
        audit_corrections(m, 'final', [row], games); counts['fresh_final_legality_games'] += 1
    outcomes = []; updates = []; fits = []; controls = 0
    for seed in m['design']['training_seeds']:
        folder = root/str(seed); models, _, _ = initialize(m, parent, historical, seed); ev = schedule[str(seed)]['development']
        part = audit_evaluation(folder/'parent', m, models, ev, m['pool']['selected']['development'], seed, 'parent', 'development')
        outcomes += part; counts['evaluation_games'] += len(part)
        for arm in m['design']['arms']:
            case = folder/arm; models, optimizer, steps = initialize(m, parent, historical, seed)
            expected = {'before': suite_metrics(models, suite, m['learner']['model'])}
            if arm == 'candidate':
                models, optimizer, replay = audit_warm(case/'warm', m, proposal, seed, parent, historical, samples, diagnostic=True)
                fits.append(replay)
                part = audit_evaluation(folder/'warm-only', m, models, ev, m['pool']['selected']['development'], seed, 'warm-only', 'development')
                outcomes += part; counts['evaluation_games'] += len(part)
            expected['after'] = suite_metrics(models, suite, m['learner']['model'])
            require(expected == archive.strict_json(case/'suite-metrics.json'), 'Post-fit fixture audit mismatch')
            gae = corrected_learner_controls(m, labels, models); controls += len(gae)
            require(gae == archive.strict_json(case/'corrected-learner-gae.json'), 'Post-fit corrected learner GAE drift')
            ct = session_contract(m, proposal, seed, arm, case, models, diagnostic=True)
            for i in range(2):
                before = case/('initial' if i == 0 else f'round-{i-1}/after')/'run-manifest.json'
                checked, cursor = audit_round(case/f'round-{i}', m, models, optimizer, ct,
                    schedule[str(seed)][arm][i*64:(i+1)*64], before, steps, dex)
                steps = cursor['steps']; updates.append({'seed': seed, 'arm': arm, 'round': i, 'audit': checked})
                counts['validation_training_games'] += 64
            normal_exit(archive.strict_json(case/'round-1/recovery-command/command.json'), outer=True)
            check_recovery(exact_manifest(case/'round-1/live/replay/run-manifest.json'), archive.strict_json(case/'round-1/rollout.json'))
            counts['recovery_replays'] += 64
            part = audit_evaluation(case/'evaluation', m, models, ev, m['pool']['selected']['development'], seed, arm, 'development')
            outcomes += part; counts['evaluation_games'] += len(part)
            counts['learned_reference_controls'] += audit_learned_control(case/'learned-control', m, models, seed, arm, count=8)
    counts['fixed_law_ablations'] = fixed_law_ablations(root/'fixed-law-ablations', m, proposal, corpora, parent, historical, None, audit=True)
    require(counts == d['counts'] == execution_counts(m, diagnostic=True) and outcomes == archive.strict_json(root/'outcomes.json')
            and len(updates) == 12 and len(fits) == 3 and controls == 24, 'Competence integration audit floors')
    source_guard(m); out = fresh_output(Path(out)); out.mkdir()
    write_json(out/'ppo-audits.json', updates); write_json(out/'teacher-replays.json', fits)
    return seal(out, {'schema': 'competence-integration-audit-v1', 'passed': True,
        'proposal': binding(Path(proposal)), 'diagnostic': binding(Path(result_path)), 'counts': counts,
        'verified_ppo_updates': len(updates), 'verified_supervised_replays': len(fits), 'verified_cold_recoveries': 6,
        'corrected_learner_gae_controls': controls, 'information_controls': information,
        'request_correction_contract_sha256': digest(CONTRACT), 'primary_training_credit': 0})
