"""Label repeatability, family-held-out action rankings and whole-game effects."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .joint_target_statistics import latency
from .joint_value import choose, fit, rank
from .protect_branches import family_interval
from .restricted_capability import require


def attach_returns(roots, records):
    by_case = defaultdict(dict)
    for r in records:
        key = (r['stream'],r['command'],r['choice'])
        require(key not in by_case[r['branch_case']], 'Duplicate joint value outcome cell')
        by_case[r['branch_case']][key] = r
    require(set(by_case)=={r['case_id'] for r in roots}, 'Foreign or missing joint value roots')
    fitted = []
    for c in roots:
        cells = by_case[c['case_id']]
        w = [x['weight'] for x in c['commands']]
        candidates = c['menu']['candidates']
        n = len(candidates)
        require(len(cells)==2*len(w)*n, 'Missing joint value cell')
        terms, leaves = [], []
        for stream in (0,1):
            before = None
            for k in range(len(w)):
                events = [cells[stream,k,i]['event'] for i in range(n)]
                side = 1-c['learner_side']
                require(all(e['before']==events[0]['before'] and e['decisions'][side]==events[0]['decisions'][side]
                            for e in events), 'Joint value fork did not share actors and opposing command')
                before = events[0]['before'] if before is None else before
                require(all(e['before']==before for e in events), 'Actor changed across opposing commands')
            terms.append([sum(w[k]*(cells[stream,k,i]['reward']+1)/2 for k in range(len(w))) for i in range(n)])
            leaves.append([sum(w[k]*cells[stream,k,i]['leaf_score'] for k in range(len(w))) for i in range(n)])
        fitted.append(c | {'terminal_streams':terms,'leaf_streams':leaves,
            'terminal_mean':[(a+b)/2 for a,b in zip(*terms,strict=True)]})
    return fitted


def row(case, value):
    return {'seed':case['seed'],'families':case['families'],'learner_side':case['learner_side'],
            'context_id':case['case_id'],'value':float(value)}


def classify_rank(scores, measured):
    correct, compared = 0., 0
    for a,b in combinations(range(len(scores)),2):
        d = measured[a]-measured[b]
        if abs(d)<.125:
            continue
        e = scores[a]-scores[b]
        correct += 1. if d*e>0 else .5 if e==0 else 0.
        compared += 1
    return (correct/compared if compared else None), compared


def training_report(cases):
    require(len(cases)==len({c['case_id'] for c in cases}) and {c['fold'] for c in cases}==set(range(4)),
            'Duplicate episode or incomplete family fold')
    coverage = Counter(); ranks = defaultdict(list); folds = []
    opportunity, cross, one_step = [],[],[]
    nonzero_span, changed_leaf, repeatable, distinct_winner = 0,0,0,0
    for c in cases:
        stats = c['menu']['coverage']; s0,s1 = c['terminal_streams']
        v0,v1 = c['leaf_streams']; mean = c['terminal_mean']
        coverage['roots'] += 1; coverage['raw_legal'] += stats['raw_legal']
        coverage['distinct_excluded'] += stats['excluded_distinct']; coverage['mega_duplicates'] += stats['deduplicated_mega_variants']
        for kind in ('damage','support','switch'):
            coverage[kind+'_available'] += kind in stats['available_kinds']
            coverage[kind+'_represented'] += kind in stats['represented_kinds']
        for k in ('non_guard_support_available','non_guard_support_represented','policy_mode_excluded','tactical_mode_excluded'):
            coverage[k] += int(stats[k])
        coverage['menus_of_'+str(len(mean))] += 1
        coverage['argmax_position'] += c['root_ordinal']==c['requested_ordinal']
        nonzero_span += max(mean)>min(mean)
        a,b = int(np.argmax(s0)),int(np.argmax(s1))
        repeatable += int(a==b)
        distinct_winner += int(a==b and a!=0 and s0[a]>s0[0] and s1[a]>s1[0])
        i,j = int(np.argmax(v0)),int(np.argmax(v1))
        changed_leaf += int(i!=0)+int(j!=0)
        opportunity.append(row(c,max(mean)-mean[0]))
        cross.append(row(c,(s1[a]-s1[0]+s0[b]-s0[0])/2))
        one_step.append(row(c,(s1[i]-s1[0]+s0[j]-s0[0])/2))
    for k in range(4):
        train = [c for c in cases if c['fold']!=k]
        held = [c for c in cases if c['fold']==k]
        hold_families = {f for c in held for f in c['families']}
        fit_families = {f for c in train for f in c['families']}
        require(hold_families and not hold_families & fit_families, 'Both owners must be held out from the fold fit')
        x, y = fit(train), fit(train,simple=True)
        folds.append({'fold':k,'train_roots':len(train),'held_roots':len(held),'held_families':sorted(hold_families),
                      'train_families':sorted(fit_families)})
        for c in held:
            candidates = c['menu']['candidates']; m = c['terminal_mean']
            rich,simple = rank(candidates,x),rank(candidates,y)
            entries = {'sampled_parent':([0.]*len(m),0), 'policy_log_probability':([r['logp'] for r in candidates],None),
                       'actor_only_tactical':([r['tactical'] for r in candidates],None),
                       'simple_ridge':(simple,choose(simple)), 'joint_value':(rich,choose(rich))}
            for name,(score,selected) in entries.items():
                index = int(np.argmax(score)) if selected is None else selected
                confidence, n_pairs = classify_rank(score,m)
                ranks[name].append(row(c,m[index]-m[0]) | {'chosen':index,'pair_concordance':confidence,
                      'informative_pairs':n_pairs,'regret':max(m)-m[index],
                      'first_stream_gain':c['terminal_streams'][0][index]-c['terminal_streams'][0][0],
                      'second_stream_gain':c['terminal_streams'][1][index]-c['terminal_streams'][1][0]})
    evaluation = {}
    for name, rows in ranks.items():
        r = [x['pair_concordance'] for x in rows if x['pair_concordance'] is not None]
        evaluation[name] = {'score':family_interval(rows,seed=2026111950),'eligible_roots':len(rows),
            'informative_roots':len(r),'informative_pairs':sum(x['informative_pairs'] for x in rows),
            'rank_concordance':None if not r else sum(r)/len(r),'selected_other':sum(x['chosen']!=0 for x in rows),
            'mean_regret':sum(x['regret'] for x in rows)/len(rows),
            'stream_gains':[sum(x[k] for x in rows)/len(rows) for k in ('first_stream_gain','second_stream_gain')]}
    return {'candidate_coverage':dict(coverage),'folds':folds,'held_family':evaluation,
        'opportunity':{'roots_with_different_terminal_means':nonzero_span,'same_winner_across_streams':repeatable,
            'same_nonparent_winner_improves_both_streams':distinct_winner,
            'hindsight':family_interval(opportunity,seed=2026111951), 'cross_stream':family_interval(cross,seed=2026111952),
            'diagnostic_one_step':family_interval(one_step,seed=2026111953),'one_step_changed_suggestions':changed_leaf}}, ranks


def play_report(pairs,decisions,gates):
    interval = family_interval([p | {'value':p['score_delta']} for p in pairs],seed=2026111954)
    changed = [p for p in pairs if p['first_change'] is not None]
    gain_by_ancestry = list(interval['per_seed'].values())
    p95 = latency([t['rule_ns'] for t in decisions if len(t['menu']['candidates'])>1])
    effects = Counter(int(p['score_delta']>0)-int(p['score_delta']<0) for p in pairs)
    opportunity = {}
    for arm in ('parent','value'):
        subset = [d for d in decisions if d['arm']==arm]
        selected = [d for d in subset if d['changed']]
        opportunity[arm] = {'moves':len(subset),'multi_choice':sum(len(d['menu']['candidates'])>1 for d in subset),
            'would_override':sum(d['chosen']!=0 for d in subset), 'overrides':len(selected),
            'action_kinds':dict(Counter(k for d in selected for k in d['menu']['candidates'][d['chosen']]['kinds']))}
    filters = {'score':interval['mean']>=gates['score'],'lower95':interval['lower95']>gates['lower95'],
               'ancestry_floor':min(gain_by_ancestry)>=gates['ancestry_floor'],
               'positive_ancestries':sum(g>0 for g in gain_by_ancestry)>=2,
               'changed_contexts':len(changed)>=gates['changed_contexts'],
               'p95_ms':p95 is not None and p95['p95']<=gates['p95_ms']}
    by_ancestry = {}
    for seed in sorted({p['seed'] for p in pairs}):
        show = [p for p in pairs if p['seed']==seed]
        by_ancestry[str(seed)] = {'pairs':len(show),'changed':sum(p['first_change'] is not None for p in show),
            'directions':dict(Counter(int(p['score_delta']>0)-int(p['score_delta']<0) for p in show))}
    strata = {}
    for mode in ('cts','ots'):
        for side in (0,1):
            group = [p['score_delta'] for p in pairs if p['mode']==mode and p['learner_side']==side]
            strata[f'{mode}-side{side}'] = {'pairs':len(group),'gain':sum(group)/len(group)}
    return {'contexts':len(pairs),'score_parent':sum((p['parent_reward']+1)/2 for p in pairs)/len(pairs),
            'score_value':sum((p['value_reward']+1)/2 for p in pairs)/len(pairs),
            'score_interval':interval,'directions':dict(effects),'unchanged_contexts':len(pairs)-len(changed),
            'changed_contexts':len(changed), 'changed_gain':None if not changed else sum(p['score_delta'] for p in changed)/len(changed),
            'held_first_changes':sum(p['first_change']['credited_boundary']>p['first_change']['attempt_boundary'] for p in changed),
            'by_ancestry':by_ancestry,'mode_side':strata,'opportunities':opportunity,'added_rule_ms':p95,
            'screens':filters,'pass':all(filters.values())}
