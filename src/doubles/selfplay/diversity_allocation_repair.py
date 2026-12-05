"""Exact one-line preflight repair over immutable P3AY source capsules."""
from pathlib import Path
from .provenance import digest,file_hash
ROOT=Path(__file__).resolve().parents[3]
READER='scripts/assess_selfplay_diversity_campaign.py'
OLD="parts,loads,ordered=block_allocation(s['games'],lanes,work['values']);data="
NEW="parts,loads,ordered=block_allocation(s['games'],lanes,work['values'],size);data="


def reader_namespace():
    text=(ROOT/READER).read_text(encoding='utf-8')
    if text.count(OLD)!=1:raise ValueError('Immutable allocation-reader anchor changed')
    patched=text.replace(OLD,NEW);ns={'__name__':'isolated_allocation_reader_repair','__file__':str(ROOT/READER)}
    exec(compile(patched,str(ROOT/READER),'exec'),ns)
    return ns


def read_contract(path):return reader_namespace()['read_contract'](path)


def assess(*args,**kwargs):return reader_namespace()['assess'](*args,**kwargs)


def benchmark(*args,**kwargs):
    name='scripts/benchmark_selfplay_diversity_coverage.py';text=(ROOT/name).read_text(encoding='utf-8')
    old='from scripts.assess_selfplay_diversity_campaign import read_contract'
    new='from src.doubles.selfplay.diversity_allocation_repair import read_contract'
    if text.count(old)!=1:raise ValueError('Immutable benchmark reader import changed')
    ns={'__name__':'isolated_allocation_benchmark_repair','__file__':str(ROOT/name)}
    exec(compile(text.replace(old,new),str(ROOT/name),'exec'),ns)
    return ns['benchmark'](*args,**kwargs)
