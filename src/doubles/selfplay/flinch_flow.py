"""Finite overapproximation of one turn's flinch lifetime, conditional on sources.

This is a control-flow model, never a battle simulator or reachability sampler.
Moves may execute in every order after voluntary switches. Attacks may knock out
arbitrary subsets and replacements may refill any dead slots. These relaxations
add paths; source-bound premises are still required for a simulator conclusion.
"""
from itertools import product

def subsets(mask):
    value=mask
    while True:
        yield value
        if value==0:return
        value=(value-1)&mask

def check_flow(*,switches_first=True,pivot_block=True,forced_slots_only=True,expire=True):
    visited=set();counts={};counterexample=None;examples={}
    def hit(kind,trace):
        counts[kind]=counts.get(kind,0)+1;examples.setdefault(kind,trace)
    def fail(kind,trace):
        nonlocal counterexample
        if counterexample is None:counterexample={'kind':kind,'trace':trace}
    def visit(actions,pending,alive,flinch,trace):
        key=(actions,pending,alive,flinch)
        if key in visited:return
        visited.add(key)
        if flinch&~alive:raise AssertionError('Dead flag escaped resolved-faint edge')
        if not alive&3 or not alive&12:
            hit('terminal_before_residual_with_live_flinch' if flinch else 'terminal_before_residual',trace)
            # Terminal is absorbing, never a next ordinary request.
            return
        if not pending:
            for killed in subsets(alive):
                living=alive&~killed;flags=flinch&living
                if not living&3 or not living&12:
                    hit('terminal_during_residual',trace+('residual-knockout',));continue
                after=0 if expire else flags
                hit('residual_expiry',trace+('residual-expiry',))
                if after:fail('ordinary_request_retains_flinch',trace+('ordinary-request',))
            return
        switches=[u for u in range(4) if pending>>u&1 and actions[u]=='S']
        eligible=switches if switches_first and switches else [u for u in range(4) if pending>>u&1]
        for u in eligible:
            bit=1<<u;next_pending=pending&~bit;kind=actions[u];t=trace+(f'{kind}{u}',)
            if not alive&bit:
                visit(actions,next_pending,alive,flinch,t+('skip-dead',));continue
            if kind=='S':
                if flinch&bit:fail('living_flinched_voluntary_switch',t)
                hit('voluntary_switch_clear',t);visit(actions,next_pending,alive,flinch&~bit,t);continue
            if flinch&bit and (kind!='P' or pivot_block):
                hit('flinch_blocks_action',t);visit(actions,next_pending,alive,flinch,t+('cant-flinch',));continue
            # Freeze/paralysis/Protect/accuracy/immunity/failed secondary may
            # prevent application or a pivot, without clearing existing flinch.
            visit(actions,next_pending,alive,flinch,t+('no-effect',))
            if kind=='F':
                for target in range(4):
                    flag=1<<target
                    if target==u or not alive&flag:continue
                    hit('application_existing' if flinch&flag else 'application_new',t)
                    visit(actions,next_pending,alive,flinch|flag,t+(f'flinch{target}',))
                    killed=flag;living=alive&~killed
                    hit('application_knockout_then_faint_clear',t)
                    replace(actions,next_pending&~killed,living,flinch&living,t+(f'ko{target}',))
            elif kind=='P':
                if flinch&bit:fail('living_flinched_pivot',t)
                hit('pivot_interruption',t)
                forced=bit if forced_slots_only else alive
                for target in range(4):
                    flag=1<<target
                    if not forced&flag:continue
                    if flinch&flag:fail('living_flinched_forced_switch',t+(f'force{target}',))
                    visit(actions,next_pending,alive,flinch&~flag,t+(f'pivot-replacement{target}',))
            else:
                for killed in subsets(alive):
                    if killed:replace(actions,next_pending&~killed,alive&~killed,flinch&~killed,t+(f'attack-ko-mask{killed}',))
    def replace(actions,pending,alive,flinch,trace):
        # Reserves, ties and single-reserve two-slot choices are overapproximated.
        # Only dead positions may be forced replacements; incoming flags are zero.
        for filled in subsets(15&~alive):
            hit('faint_replacement_interruption',trace)
            visit(actions,pending,alive|filled,flinch,trace+(f'refill-mask{filled}',))
    for actions in product('SFPO',repeat=4):visit(actions,15,15,0,('ordinary-root',))
    return {'schema':'flinch-one-turn-overapproximation-v1','templates':256,'abstract_states':len(visited),'edges':counts,'examples':examples,'counterexample':counterexample,'conditional_model_pass':counterexample is None,'normal_games':0,'frequency_samples':0,'admission_games':0,'source_premises_required':True}

def before_move(status,time,defrost,thaw_success,flinch,paralyzed_block):
    """Abstract callback order; consumes only the conditional draws listed here."""
    draws=[];after=status
    if status=='frz' and not defrost:
        time-=1
        if time>0:draws.append('thaw')
        if time<=0 or thaw_success:after='';time=0
        else:return {'cant':'frz','status':after,'time':time,'draws':draws,'pp_spent':False}
    if flinch:return {'cant':'flinch','status':after,'time':time,'draws':draws,'pp_spent':False}
    if after=='par':
        draws.append('paralysis')
        if paralyzed_block:return {'cant':'par','status':after,'time':time,'draws':draws,'pp_spent':False}
    return {'cant':None,'status':after,'time':time,'draws':draws,'pp_spent':True}
