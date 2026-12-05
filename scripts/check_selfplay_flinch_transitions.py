"""Checked reuse of isolated fixture compiler; actual flinch move/action stages."""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.flinch_transitions import summarize
def check(out,build):
    path=ROOT/'scripts/check_selfplay_protect_transitions.py';text=path.read_text(encoding='utf-8')
    for old,new in [('protect_transitions','flinch_transitions'),('protect_fixtures','flinch_fixtures'),('isolated-protect-transitions','isolated-flinch-transitions')]:
        if old not in text:raise ValueError('Flinch compiler adapter source drift')
        text=text.replace(old,new)
    old="first=result['stages'][0];summaries.append({'id':row['id'],'counter':row['counter'],'status':row['status'],'will_act':row['will_act'],'protect':first['protect'],'words_after_move':len(first['words']),'words_after_residuals':len(result['stages'][2]['words'])})"
    if text.count(old)!=1:raise ValueError('Flinch summary adapter drift')
    text=text.replace(old,'summaries.append(summarize(row,result))')
    scope={'__file__':str(path),'__name__':'flinch_fixture_compiler','summarize':summarize};exec(compile(text,str(path),'exec'),scope)
    scope['SOURCES']+=('scripts/check_selfplay_protect_transitions.py','src/doubles/selfplay/protect_transitions.py')
    return scope['check'](out,build)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();check(a.out,a.build)
