"""Finite supplied clear-kernel matrix and source-bound flinch lifetime sites."""
from itertools import product
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
def fixtures():
    return [{'id':f'life-{i:03d}','uid':u,'flinch':f,'status':s,'operation':op,'stage':v} for i,(u,f,s,op,v) in enumerate(product(range(12),(False,True),(0,2,6),('switch','faint'),(-6,6)))]
def csv(row):return ','.join(map(str,[row['id'],row['uid'],int(row['flinch']),row['status'],int(row['operation']=='faint'),row['stage']]))

def source_sites(build):
    """Exact declarations/call sites. This inventory is not a semantic proof."""
    engine=Path(build['engine_root']);native=Path(build['artifacts']['battle_core.rs']['path']).parent
    checks=[
      (engine/'dist/data/conditions.js','this.runEvent("Flinch", pokemon);','block callback'),
      (engine/'dist/sim/battle-actions.js','this.moveHit(target, source, move, secondary, true, isSelf);','eligible secondary application'),
      (engine/'dist/sim/battle-actions.js','oldActive.clearVolatile();','living switch-out clear'),
      (engine/'dist/sim/battle.js','pokemon.clearVolatile(false);','resolved faint clear'),
      (engine/'dist/sim/pokemon.js','clearVolatile(includeSwitchFlags = true) {','shared original clear kernel'),
      (engine/'dist/sim/pokemon.js','if (linkedPokemon) {','removeVolatile after deletion; residual expiry observer'),
      (native/'battle_core.rs','self.state.flinch[u]=0;self.callbacks.clear(u);','faint clear kernel'),
      (native/'battle_core.rs','if triggered&&self.mon(t).hp>0 {','secondary living-target guard'),
      (native/'battle_loop.rs','self.core.state.flinch[u]=0;self.core.callbacks.clear(u);','switch clear kernel'),
      (native/'battle_loop.rs','self.core.jfaints();self.core.faint_cleanup();','normal action-loop clear dispatch'),
      (native/'battle_loop.rs','6=>{self.core.state.flinch[u]=0;','residual expiry kernel'),
    ];rows=[]
    from .provenance import file_hash
    for path,needle,role in checks:
        lines=path.read_text(encoding='utf-8').splitlines();hits=[i+1 for i,s in enumerate(lines) if needle in s]
        if len(hits)!=1:raise ValueError('Flinch lifetime source site drift: '+role)
        rows.append({'path':str(path),'sha256':file_hash(path),'line':hits[0],'needle':needle,'role':role})
    runtime_names=[n for n in build['artifacts'] if '/' not in n and n.endswith('.rs')]
    mentions=[]
    for name in runtime_names:
        if name=='flinch_audit.rs':continue
        path=Path(build['artifacts'][name]['path']);text=path.read_text(encoding='utf-8').split('#[cfg(test)]',1)[0]
        for i,line in enumerate(text.splitlines(),1):
            if 'flinch' in line:mentions.append({'file':name,'line':i,'text':line.strip()})
    return {'sites':rows,'native_runtime_mentions':mentions,'claim':'Exact lexical site inventory plus isolated kernel tests; not complete source control-flow or all-context future-state proof'}
