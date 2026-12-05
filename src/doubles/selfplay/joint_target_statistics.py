"""Training branch effects and predeclared whole-battle targeting contrasts."""
from collections import Counter, defaultdict

import numpy as np

from .joint_target_rollouts import ARMS, STREAMS
from .joint_targeting import THRESHOLDS, should_redirect
from .protect_branches import family_interval
from .protect_command_labels import classify
from .restricted_capability import require


def contrasts(case, receipts, preference):
    opts = case['pair']
    cells = []
    for i,command in enumerate(case['commands']):
        deltas, kos, corrections = [], [], 0
        for stream in range(STREAMS):
            parent, child = [receipts[i, stream, arm] for arm in ARMS]
            side = case['learner_side']
            a,b = parent['event'], child['event']
            require(a['before']==b['before'] and a['decisions'][1-side]==b['decisions'][1-side],
                    'Training alternatives did not share opponent command and root actors')
            deltas.append((child['reward']-parent['reward'])/2.)
            if parent['board_after'] is None or child['board_after'] is None:
                kos.append(None); corrections += 1
            else:
                def net(board):
                    return sum(bool(f['fainted']) for f in board['foe'])-sum(bool(a['fainted']) for a in board['ally'])
                kos.append(net(child['board_after'])-net(parent['board_after']))
        cells.append({'candidate': command['candidate'], 'weight':command['weight'], 'redirect_deltas':deltas,
                      'immediate_net_ko_delta':kos, 'root_correction_pairs':corrections})
    stream_means = [sum(c['weight']*c['redirect_deltas'][s] for c in cells) for s in range(STREAMS)]
    focus_sign = 1 if opts['style']=='focus' else -1
    mean,status = classify([focus_sign*x for x in stream_means])
    class_name = {'favorable':'focus', 'costly':'split'}.get(status,status)
    command_means = [sum(x['redirect_deltas'])/STREAMS for x in cells]
    return case | {'preference': preference, 'cells':cells, 'redirect_effect': sum(stream_means)/STREAMS,
        'focus_effect':mean, 'focus_streams':[focus_sign*v for v in stream_means], 'label':class_name,
        'archived_command_effect': command_means[0], 'command_range':max(command_means)-min(command_means),
        'command_sign_change':min(command_means)<0<max(command_means)}


def training_results(cases, receipts, preferences, availability):
    by_case = defaultdict(dict)
    for r in receipts:
        key = (r['command'],r['stream'],r['arm'])
        require(key not in by_case[r['branch_case']], 'Duplicate targeting rollout cell')
        by_case[r['branch_case']][key] = r
    by_id = {r['case_id']:r for r in preferences}
    require({c['case_id'] for c in cases}==set(by_case)==set(by_id) and len(by_id)==len(preferences),
            'Incomplete targeting training evidence')
    labeled = [contrasts(c,by_case[c['case_id']],by_id[c['case_id']]) for c in cases]
    phase = Counter(row['label'] for row in labeled)
    scores = []
    for t in THRESHOLDS:
        fires = [should_redirect(c['pair'],t) for c in labeled]
        groups = Counter(c['seed'] for c,fire in zip(labeled,fires,strict=True) if fire)
        n_fires = sum(fires)
        weighted = sum(c['redirect_effect'] for c,fire in zip(labeled,fires,strict=True) if fire)/len(labeled)
        archived = sum(c['archived_command_effect'] for c,fire in zip(labeled,fires,strict=True) if fire)/len(labeled)
        scores.append({'thresholds':t, 'weighted_gain_per_eligible_case':weighted,
                       'archived_command_gain_per_eligible_case':archived, 'fires':n_fires,
                       'fires_by_ancestry':{str(k):v for k,v in groups.items()},
                       'support_pass':n_fires>=10 and len(groups)==3 and min(groups.values())>=2})
    candidates = [r for r in scores if r['support_pass']]
    chosen = max(candidates, key=lambda r:(min(r['weighted_gain_per_eligible_case'],r['archived_command_gain_per_eligible_case']),
                                          -r['fires']), default=None)
    rule = None if chosen is None else chosen['thresholds']
    examples = {}
    for label in ('focus','split','small_or_tied','conflict'):
        c = max((r for r in labeled if r['label']==label),key=lambda r:abs(r['focus_effect']),default=None)
        if c is not None:
            examples[label] = {'case_id': c['case_id'], 'ancestry':c['seed'], 'pair':c['pair'],
                               'focus_delta':c['focus_effect'], 'focus_streams':c['focus_streams'], 'commands':c['cells']}
    keep_parent = 0.
    force_focus = sum(c['redirect_effect'] for c in labeled if c['pair']['style']=='focus')/len(labeled)
    directional = [c for c in labeled if c['label'] in ('focus','split')]
    result = {'training_episodes':len(availability), 'eligible_episodes':len(labeled),
        'training_move_requests':sum(r['move_requests'] for r in availability),
        'training_eligible_requests':sum(r['eligible_requests'] for r in availability),
        'support_histogram':dict(Counter(len(c['commands']) for c in labeled)),
        'commands_changing_sign':sum(c['command_sign_change'] for c in labeled),
        'command_range_at_least_25pp':sum(c['command_range']>=.25 for c in labeled),
        'clear_and_uncertain_labels':dict(phase), 'focus_minus_split':family_interval(
            [c | {'value':c['focus_effect']} for c in labeled],seed=2026111911),
        'parent_sample_style':dict(Counter(c['pair']['parent_style'] for c in labeled)),
        'parent_higher_probability_style':dict(Counter(c['preference']['higher_probability_style'] for c in labeled)),
        'parent_sample_matches_clear_label':sum(c['pair']['parent_style']==c['label'] for c in directional),
        'parent_preference_matches_clear_label':sum(c['preference']['higher_probability_style']==c['label'] for c in directional),
        'always_keep':keep_parent, 'always_focus':force_focus, 'threshold_comparisons':scores,
        'examples':examples, 'rule':rule}
    return labeled,result


def latency(values):
    if not values:
        return None
    return {k:float(v/1e6) for k,v in zip(('p50','p95','p99','max'),np.percentile(values,[50,95,99,100]),strict=True)}


def play_results(pairs, traces, gates, seed=2026111941):
    interval = family_interval([r | {'value':r['score_delta']} for r in pairs],seed=seed)
    per = Counter(int(r['score_delta']>0)-int(r['score_delta']<0) for r in pairs)
    n = len(pairs)
    parent = sum((r['parent_reward']+1)/2 for r in pairs)/n
    child = sum((r['redirect_reward']+1)/2 for r in pairs)/n
    opportunity = {}
    for arm in ARMS:
        opps = [r[arm] for r in pairs]
        style, sampled = Counter(), Counter()
        for r in opps:
            style.update(r['style_switches']); sampled.update(r['parent_styles'])
        opportunity[arm] = {k:sum(r[k] for r in opps) for k in ('move_requests','eligible','would_redirect','redirects','committed_redirects')}
        opportunity[arm].update(eligible_battles=sum(r['eligible']>0 for r in opps),
                                  style_switches=dict(style), parent_sample_styles=dict(sampled))
    touched = [r for r in pairs if r['first_divergence'] is not None]
    changes = Counter(int(r['score_delta']>0)-int(r['score_delta']<0) for r in touched)
    first = Counter(r['first_divergence']['turn'] for r in touched)
    strata = {}
    for mode in ('cts','ots'):
        for side in (0,1):
            subset = [r['score_delta'] for r in pairs if r['mode']==mode and r['learner_side']==side]
            strata[f'{mode}-side{side}'] = {'contexts':len(subset),'gain':sum(subset)/len(subset)}
    delays = {'all_learner_move_requests':latency([t['overhead_ns'] for t in traces]),
              'eligible_learner_move_requests':latency([t['overhead_ns'] for t in traces if t['analysis'] is not None]),
              'actual_redirects':latency([t['overhead_ns'] for t in traces if t['applied']])}
    gains = list(interval['per_seed'].values())
    passed = {'minimum_score_gain':interval['mean']>=gates['minimum_score_gain'],
              'positive_lower_95':interval['lower95']>gates['lower95'],
              'ancestry_floor':min(gains)>=gates['ancestry_floor'],
              'positive_ancestries':sum(g>0 for g in gains)>=gates['positive_ancestries'],
              'minimum_changed_contexts':len(touched)>=gates['minimum_changed_contexts'],
              'eligible_p95_ms':delays['eligible_learner_move_requests'] is not None
                  and delays['eligible_learner_move_requests']['p95']<=gates['eligible_p95_ms']}
    return {'contexts':n,'score_parent':parent,'score_redirect':child,'interval':interval,'directions':dict(per),
            'same_preview':n,'opportunity':opportunity,'changed_contexts':len(touched), 'changed_directions':dict(changes),
            'intervention_score_delta':None if not touched else sum(r['score_delta'] for r in touched)/len(touched),
            'first_divergence_turn':dict(first), 'mode_and_side':strata, 'rule_added_latency_ms':delays,
            'rejected_first_redirects':sum(r['first_divergence']['request_correction'] for r in touched),
            'gates':passed, 'pass':all(passed.values())}
