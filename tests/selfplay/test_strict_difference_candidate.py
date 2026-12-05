"""Preserve the original first-difference contract, including rejection semantics."""
import copy,itertools,math,random
import pytest
from scripts.check_selfplay_battle import difference as original
from src.doubles.selfplay.strict_difference_candidate import difference as candidate
from scripts.profile_selfplay_comparison_candidate import mutations,benchmark

SCALARS=[None,False,True,0,1,0.0,1.0,'']


@pytest.mark.parametrize('a,b',list(itertools.product(SCALARS,repeat=2)))
def test_scalar_types_values_and_numeric_equality(a,b):
    assert candidate(a,b,'prefix')==original(a,b,'prefix')


@pytest.mark.parametrize('a,b',[
    ({'a':[True]},{'a':[1]}),({'x':[0]},{'x':[False]}),([1],[1.]),([None],[False]),
    ({'a':1,'b':2},{'a':1}),({'b':2,'a':1},{'a':2,'b':3}),([1,2],[1]),
    ({'x':[{'a':[1,2]}]},{'x':[{'a':[1,3]}]}),([],{}),({'x':[]},{'x':{}}),
    ({'x.y':[1]},{'x.y':[2]}),({1:'a'},{True:'b'}),((True,),(1,)),
    ({'empty':[]},{'empty':[]}),([{},[]],[{},[]])])
def test_first_path_key_order_lengths_and_nested_types(a,b):
    assert candidate(a,b,'root')==original(a,b,'root')


def test_no_python_equality_or_identity_shortcuts():
    a={'deep':[{'number':True,'array':[1,2]}]};b={'deep':[{'number':1,'array':[1,2]}]}
    assert a==b and candidate(a,b)==('.deep.0.number',True,1)
    nan=float('nan');a=[{'x':nan}]
    for fn in (candidate,original):
        result=fn(a,a)
        assert result[0]=='.0.x' and math.isnan(result[1]) and math.isnan(result[2])


@pytest.mark.parametrize('seed',range(12))
def test_nested_fuzz_equal_and_negative_mutations(seed):
    rng=random.Random(seed)
    def tree(depth):
        if depth==0 or rng.random()<.4:return rng.choice(SCALARS+['value',-2,3.5])
        if rng.random()<.5:return [tree(depth-1) for _ in range(rng.randrange(5))]
        return {str(i):tree(depth-1) for i in range(rng.randrange(5))}
    for _ in range(30):
        a=tree(5);before=copy.deepcopy(a);assert candidate(a,copy.deepcopy(a)) is None
        for name,b in mutations(a):
            assert candidate(a,b)==original(a,b) and candidate(a,b) is not None
        assert a==before


@pytest.mark.parametrize('cls',[dict,list])
def test_container_subclasses_match_original(cls):
    class Sub(cls):pass
    a=Sub({'a':[1,2]} if cls is dict else [{'a':1},2]);b=copy.deepcopy(a)
    assert candidate(a,b)==original(a,b)
    assert candidate(a,dict(a) if cls is dict else list(a))==original(a,dict(a) if cls is dict else list(a))


def test_mutation_profile_and_counterbalanced_timing_contract():
    value={'a':[True,None,1,1.,'x'], 'empty':{}}
    for _,mutant in mutations(value):assert candidate(value,mutant)==original(value,mutant)
    result=benchmark([(value,copy.deepcopy(value))],4)
    assert [r['order'][0] for r in result['trials']]==['original','candidate']*2
    assert result['timed_pairs_per_trial']==1 and result['candidate_median_seconds']>0


def test_archive_mutations_exercise_python_equal_strict_type_rejection():
    value={'nested':[True]};mutant=dict(mutations(value))['bool-to-equal-int']
    assert value==mutant and candidate(value,mutant)==('.nested.0',True,1)


@pytest.mark.parametrize('rounds',[0,1,3,True])
def test_invalid_timing_experiment_rejected(rounds):
    with pytest.raises(ValueError):benchmark([(1,1)],rounds)


def test_empty_timing_experiment_rejected():
    with pytest.raises(ValueError):benchmark([])
