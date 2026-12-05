"""Exact deterministic source-law arguments, without a conditional-IID claim."""
from .protect_transitions import A,C,MASK,words
from .integer_law import N,WIDTHS,bins,verify_partition

def limb_argument():
    # Original JS multiplyAdd uses >>>16, which first truncates to uint32.
    # For this fixed multiplier it is exact at the two low limbs. At the next
    # limb any lost carry is a multiple of 2^16 entering the final high limb;
    # its low 16 output bits therefore stay unchanged modulo 2^64.
    coefficients=[23896,35685,27655,35173];increments=[0,0,38,40643]
    carry=0;rows=[]
    for index in (3,2,1,0):
        maximum=65535*sum(coefficients[index:])+increments[index]+carry
        rows.append({'output_limb':index,'maximum_accumulator':maximum,'uint32_exact':maximum<(1<<32),'discard_safe':index<=1})
        carry=maximum>>16
    if any(not r['uint32_exact'] for r in rows[:2]) or not all(r['uint32_exact'] or r['discard_safe'] for r in rows):raise ValueError('Unsafe original limb truncation')
    if int(''.join(f'{v:04x}' for v in coefficients),16)!=A or int(''.join(f'{v:04x}' for v in increments),16)!=C or A%4!=1 or C%2!=1:raise ValueError('Gen5 coefficients changed')
    return {'recurrence':'(A*x+C) mod 2^64, high32 returned','multiplier':str(A),'increment':str(C),'limb_bounds':rows,'bijective_step':bool(A&1),'full_period_conditions':{'modulus_power_of_two':64,'increment_odd':True,'multiplier_one_mod_four':True},'fixed_position_uniform_marginal_if_initial_state_uniform':True,'conditional_iid_proved':False,'entropy_obstruction':{'seed_states':str(1<<64),'iid_three_word_tuples':str(1<<96)},'argument':'Bijective fixed-position state map preserves a uniform initial 64-bit law. Adaptive consumption conditions on history and need not leave a uniform current seed. Source/native conditional laws are equal only under the connected pointwise simulation argument; no IID inference from samples.'}

def source_limb_next(seed):
    if len(seed)!=4 or any(type(v) is not int or not 0<=v<65536 for v in seed):raise ValueError('Four uint16 words required')
    a=[23896,35685,27655,35173];c=[0,0,38,40643];out=[0]*4;carry=0
    for i in (3,2,1,0):
        carry+=sum(seed[3-(j-i)]*a[j] for j in range(i,4))+c[i]
        out[i]=carry&65535;carry=(carry&0xffffffff)>>16
    return out,(out[0]<<16)+out[1]

def range_argument():
    counts=[verify_partition(n,bins(n)) for n in WIDTHS]
    max_width=2097152
    if (N-1)*max_width >= (1<<53):raise ValueError('JS integral product not exact')
    return {'widths':list(WIDTHS),'partition_sizes':counts,'exact_integral_product_width_bound':max_width,'integer_mapping':'from + floor(word * (to-from) / 2^32)','rare_success_masses':{str(n):{'numerator':(N+n-1)//n,'denominator':N} for n in (81,243,729)},'conditional_iid_proved':False}

def conditional_pushforward():
    return {'base':'same explicit uint16x4 seed, exact sets/selection and accepted choices','step':'same retained causal state -> same control branch and next role/range -> same LCG word/result -> same next causal state','history':'Applying the step to every actual consumer preserves words and cursor, including zero-draw branches and interrupted queues; constructor and entry are the induction base','law':'If the pointwise source argument holds for every accepted seed/history, pushforward equality holds for any common seed law, including conditioning on an observable history with positive mass','not_claimed':['independent uniform words after conditioning','cryptographic randomness','empirical trajectories prove all histories','source arguments accepted without independent review'],'requires':['complete source/control-flow cases','complete compared-or-omitted future state','exact seed/driver ownership','read-only diagnostic erasure']}
