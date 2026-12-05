"""Separate prospective counter-729 success search using the checked search core."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.provenance import file_hash
def search(out,build):
    path=ROOT/'scripts/search_selfplay_rare_protect.py';text=path.read_text(encoding='utf-8')
    edits=[('from src.doubles.selfplay.rare_protect import design,candidate,passes,contract,validate_schedule','from src.doubles.selfplay.rare_protect_success import design,candidate,passes,contract,validate_schedule'),('tools/selfplay_general/rare_protect_search.rs','tools/selfplay_general/rare_protect_success_search.rs'),("profile['calls'][:5]","profile['calls'][:6]"),("f'p3ab-selected-{i:02d}'","f'p3ab-success-{i:02d}'")]
    for a,b in edits:
        expected=2 if a in ('tools/selfplay_general/rare_protect_search.rs',"profile['calls'][:5]") else 1
        if text.count(a)!=expected:raise ValueError('Separate success search adapter drift')
        text=text.replace(a,b)
    scope={'__file__':str(path),'__name__':'separate_rare_protect_success_search'};exec(compile(text,str(path),'exec'),scope)
    scope['SOURCES']+=('scripts/search_selfplay_rare_protect_success.py','src/doubles/selfplay/rare_protect_success.py','config/selfplay/rare_protect_success.json')
    return scope['search'](out,build)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();search(a.out,a.build)
