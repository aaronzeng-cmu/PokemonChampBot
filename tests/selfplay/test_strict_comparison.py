"""Lazy path construction must preserve the original strict mismatch contract."""
import ast,copy,json,random
from pathlib import Path
import pytest
from scripts.check_selfplay_battle import difference
ROOT=Path(__file__).resolve().parents[2]

def original():
    tree=ast.parse((ROOT/'tmp/selfplay-p3aj-start-01/legacy_comparison.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='difference')
    scope={};exec(compile(ast.Module(body=[node],type_ignores=[]),'archived-comparator','exec'),scope)
    return scope['difference']

def test_strict_types_paths_keys_lengths_and_first_mismatch_match_original():
    rng=random.Random(218030)
    def tree(depth=0):
        kind=rng.randrange(6) if depth<4 else 0
        if kind==1:return [tree(depth+1) for _ in range(rng.randrange(4))]
        if kind==2:return {str(i):tree(depth+1) for i in range(rng.randrange(4))}
        return rng.choice([None,True,False,0,1,1.0,'','a',-5])
    cases=[(True,1),(1,1.0),({'x':[1]},{'x':[True]}),({'x':1},{'y':1}),([1],[1,2]),({'x':{'a':[1,2]}},{'x':{'a':[1,3]}})]
    cases += [(tree(),tree()) for _ in range(2000)]
    cases += [(x,copy.deepcopy(x)) for x in (tree() for _ in range(100))]
    baseline=original()
    for a,b in cases:assert difference(a,b,'root')==baseline(a,b,'root')
    assert difference({'x':[False]},{'x':[0]})==('.x.0',False,0)

def test_real_boundary_pairs_and_nested_mutations_preserve_mismatch_location():
    baseline=original();count=0
    path=ROOT/'tmp/selfplay-p3ai-smoke-01/reference.jsonl'
    with path.open() as f:
        for line in f:
            game=json.loads(line)
            for index in sorted({0,len(game['boundaries'])//2,len(game['boundaries'])-1}):
                a=game['boundaries'][index];b=json.loads(json.dumps(a))
                assert difference(a,b)==baseline(a,b) is None
                b['flinch'].append({'move':False})
                assert difference(a,b,'battle')==baseline(a,b,'battle');count+=1
    assert count==30
