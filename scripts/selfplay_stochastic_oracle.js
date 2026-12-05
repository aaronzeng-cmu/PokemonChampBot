"use strict";
// Small, exact source-bound adapter; the sealed Gen5 oracle remains unchanged.
const fs=require('node:fs'),Module=require('node:module'),path=require('node:path');
const edits=[
 ['const Gen5=require("./selfplay_gen5_state");','const Gen5=require("./selfplay_stochastic_state");'],
 ['const initial={gen5:checkedStream(),','const initial={mechanics:Gen5.drain(e),gen5:checkedStream(),'],
 ['boundaries.push({gen5:checkedStream(),','boundaries.push({mechanics:Gen5.drain(e),gen5:checkedStream(),'],
 ['const random=word(row.seed,n,11+s,0)/2**32;\n      return {decision_id:r.decision_id,codes:r.legal_pairs[Math.floor(random*r.legal_pairs.length)]};',
  `const random=word(row.seed,n,11+s,0)/2**32;
      let pairs=r.legal_pairs;
      if(row.mechanics_policy&&row.mechanics_policy!=='uniform'&&r.phase==='move'){
        const wanted={ice:['icebeam','scald','zapcannon'],protect:['protect'],focus:['focusblast','headsmash','dracometeor']}[row.mechanics_policy];
        if(!wanted)throw Error('Unknown mechanic policy');
        const scores=pairs.map(pair=>pair.reduce((score,code,slot)=>{const a=r.slots[slot].find(x=>x.code===code);return score+(wanted.includes(a?.move_id)?8:0)+(a?.kind==='move'?1:0);},0));
        const top=Math.max(...scores);pairs=pairs.filter((_,i)=>scores[i]===top);
      }
      return {decision_id:r.decision_id,codes:pairs[Math.floor(random*pairs.length)]};`]
];
function source(){let text=fs.readFileSync(path.join(__dirname,'selfplay_gen5_oracle.js'),'utf8').replace(/\r\n/g,'\n');for(const [old,next] of edits){if(text.split(old).length!==2)throw Error('Mechanic oracle source drift: '+old);text=text.replace(old,next);}return text;}
if(require.main===module){const m=new Module(path.join(__dirname,'selfplay_gen5_oracle.js'),module);m.filename=path.join(__dirname,'selfplay_gen5_oracle.js');m.paths=module.paths;m._compile(source(),m.filename);}
module.exports={edits,source};
